import { useCallback, useEffect, useState } from 'react'
import { api } from '../api'
import { examSeconds, formatTime } from '../exam'
import type { MockExamProblem, MockExamResult } from '../types'
import './MockExam.css'

const STORAGE_KEY = 'mock-exam'

/** Kept in this tab so a refresh or a look at another page does not lose the exam. */
interface SavedExam {
  sessionId: number
  problems: MockExamProblem[]
  answers: Record<number, string>
  flagged: number[]
  currentIdx: number
  startedAt: number
}

function loadSaved(): SavedExam | null {
  try {
    return JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? 'null') as SavedExam | null
  } catch {
    return null
  }
}

type Phase = 'idle' | 'loading' | 'exam' | 'grading' | 'results' | 'error'

export default function MockExam() {
  const [saved] = useState(loadSaved)
  const [phase, setPhase] = useState<Phase>(saved ? 'exam' : 'idle')
  const [nQuestions, setNQuestions] = useState(30)
  const [problems, setProblems] = useState<MockExamProblem[]>(saved?.problems ?? [])
  const [sessionId, setSessionId] = useState<number | null>(saved?.sessionId ?? null)
  const [answers, setAnswers] = useState<Record<number, string>>(saved?.answers ?? {})  // item_id → choice
  const [flagged, setFlagged] = useState<Set<number>>(new Set(saved?.flagged))
  const [currentIdx, setCurrentIdx] = useState(saved?.currentIdx ?? 0)
  const [startedAt, setStartedAt] = useState(saved?.startedAt ?? 0)
  const [now, setNow] = useState(() => Date.now())
  const [confirming, setConfirming] = useState(false)
  const [result, setResult] = useState<MockExamResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Measured from the start time, because browsers slow timers down in a background tab.
  const limit = examSeconds(problems.length)
  const elapsed = Math.min(limit, Math.max(0, Math.floor((now - startedAt) / 1000)))
  const timeLeft = limit - elapsed

  useEffect(() => {
    if (phase !== 'exam') return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [phase])

  useEffect(() => {
    if (phase !== 'exam' || sessionId === null) return
    const exam: SavedExam = {
      sessionId, problems, answers, flagged: [...flagged], currentIdx, startedAt,
    }
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(exam))
  }, [phase, sessionId, problems, answers, flagged, currentIdx, startedAt])

  const startExam = useCallback(async () => {
    setPhase('loading')
    setAnswers({})
    setFlagged(new Set())
    setCurrentIdx(0)
    setConfirming(false)
    setResult(null)
    try {
      const data = await api.startMockExam(nQuestions)
      setSessionId(data.session_id)
      setProblems(data.problems)
      setStartedAt(Date.now())
      setNow(Date.now())
      setPhase('exam')
    } catch (e) {
      setError(String(e))
      setPhase('error')
    }
  }, [nQuestions])

  const submitExam = useCallback(async () => {
    if (sessionId === null) return
    setPhase('grading')
    const answerList = problems.map(problem => ({
      item_id: problem.item_id,
      user_answer: answers[problem.item_id] ?? '',
    }))
    try {
      setResult(await api.gradeMockExam(sessionId, answerList, elapsed))
      sessionStorage.removeItem(STORAGE_KEY)
      setPhase('results')
    } catch (e) {
      setError(String(e))
      setPhase('error')
    }
  }, [sessionId, problems, answers, elapsed])

  // Auto-submit when time runs out
  useEffect(() => {
    if (phase === 'exam' && timeLeft === 0) {
      submitExam()
    }
  }, [timeLeft, phase, submitExam])

  const toggleFlag = (itemId: number) => {
    setFlagged(prev => {
      const next = new Set(prev)
      if (next.has(itemId)) next.delete(itemId)
      else next.add(itemId)
      return next
    })
  }

  if (phase === 'idle') {
    return (
      <div className="me-idle">
        <h2>Mock Exam</h2>
        <p className="me-desc">
          Simulates the SOA Exam FM format: timed, no immediate feedback,
          all results shown at the end.
        </p>
        <div className="me-config">
          <label className="me-label">
            Questions:
            <select
              className="me-select"
              value={nQuestions}
              onChange={e => setNQuestions(Number(e.target.value))}
            >
              <option value={10}>10 (quick drill)</option>
              <option value={20}>20 (half-length)</option>
              <option value={30}>30 (full exam)</option>
            </select>
          </label>
          <p className="me-hint">Time limit: {formatTime(examSeconds(nQuestions))} (the pace of the real exam)</p>
        </div>
        <button className="btn-primary me-start" onClick={startExam}>
          Start Exam
        </button>
      </div>
    )
  }

  if (phase === 'loading') {
    return <div className="me-loading">Generating exam…</div>
  }

  if (phase === 'grading') {
    return <div className="me-loading">Grading…</div>
  }

  if (phase === 'error') {
    return (
      <div className="me-error">
        <strong>Error</strong>
        <p>{error}</p>
        {sessionId !== null && problems.length > 0 && (
          <button className="btn-primary" onClick={submitExam}>
            Try submitting again
          </button>
        )}
      </div>
    )
  }

  if (phase === 'results' && result) {
    const pct = Math.round(result.score * 100)
    const pass = result.score >= 0.70
    return (
      <div className="me-results">
        <div className={`me-score-banner ${pass ? 'pass' : 'fail'}`}>
          <span className="me-score-big">{pct}%</span>
          <span className="me-score-label">
            {result.n_correct} / {result.n_total} correct
            &nbsp;·&nbsp;
            {formatTime(result.elapsed_s)} elapsed
            &nbsp;·&nbsp;
            {pass ? 'Pass (70% or more)' : 'Below 70%, keep studying'}
          </span>
        </div>

        <div className="me-cat-grid">
          {Object.entries(result.by_category).map(([cat, categoryResult]) => (
            <div key={cat} className="me-cat-card">
              <div className="me-cat-name">{cat}</div>
              <div className="me-cat-score">
                {categoryResult.correct}/{categoryResult.total}
                &nbsp;·&nbsp;
                {Math.round(categoryResult.correct / categoryResult.total * 100)}%
              </div>
              <div className="me-cat-bar">
                <div
                  className="me-cat-fill"
                  style={{
                    width: `${Math.round(categoryResult.correct / categoryResult.total * 100)}%`,
                    background: categoryResult.correct / categoryResult.total >= 0.7 ? '#4ade80' : '#f87171',
                  }}
                />
              </div>
            </div>
          ))}
        </div>

        <div className="me-detail">
          <h3>Question review</h3>
          <div className="me-review-list">
            {result.results.map((resultItem, i) => {
              const matchedProblem = problems.find(p => p.item_id === resultItem.item_id)
              return (
                <div key={resultItem.item_id} className={`me-review-row ${resultItem.is_correct ? 'correct' : 'wrong'}`}>
                  <span className="me-q-num">Q{i + 1}</span>
                  <span className="me-icon">{resultItem.is_correct ? '✓' : '✗'}</span>
                  <span className="me-concept-name">{matchedProblem?.concept_name}</span>
                  {!resultItem.is_correct && (
                    <span className="me-answers">
                      Your: <em>{resultItem.user_answer || 'no answer'}</em>
                      &nbsp;Correct: <strong>{resultItem.correct_answer}</strong>
                    </span>
                  )}
                </div>
              )
            })}
          </div>
        </div>

        <button className="btn-primary me-again" onClick={() => setPhase('idle')}>
          Take Another Exam
        </button>
      </div>
    )
  }

  const currentProblem = problems[currentIdx]
  const answered = Object.keys(answers).length
  const blank = problems.length - answered
  const timerClass = timeLeft < limit / 18 ? 'me-timer danger' : timeLeft < limit / 6 ? 'me-timer warn' : 'me-timer'

  return (
    <div className="me-exam">
      {/* Header bar */}
      <div className="me-exam-header">
        <span className="me-progress">
          Q{currentIdx + 1} / {problems.length}
          &nbsp;·&nbsp;
          {answered} answered
        </span>
        <span className={timerClass}>{formatTime(timeLeft)}</span>
        <button
          className="btn-submit-exam"
          onClick={() => (blank > 0 && !confirming ? setConfirming(true) : submitExam())}
          onBlur={() => setConfirming(false)}
        >
          {confirming ? `Submit with ${blank} blank?` : 'Submit Exam'}
        </button>
      </div>

      {/* Question navigator dots */}
      <div className="me-nav-dots">
        {problems.map((p, i) => (
          <button
            key={p.item_id}
            className={[
              'me-dot',
              i === currentIdx ? 'current' : '',
              answers[p.item_id] ? 'done' : '',
              flagged.has(p.item_id) ? 'flagged' : '',
            ].filter(Boolean).join(' ')}
            onClick={() => setCurrentIdx(i)}
            aria-label={`Question ${i + 1}`}
            title={`Q${i + 1}: ${p.concept_name}`}
          />
        ))}
      </div>

      {/* Problem */}
      <div className="me-problem">
        <div className="me-problem-meta">
          <span className="me-concept-tag">{currentProblem.concept_name}</span>
          <span className="me-cat-tag">{currentProblem.category}</span>
          <button
            className={`me-flag-btn ${flagged.has(currentProblem.item_id) ? 'active' : ''}`}
            onClick={() => toggleFlag(currentProblem.item_id)}
          >
            {flagged.has(currentProblem.item_id) ? 'Flagged' : 'Flag'}
          </button>
        </div>

        <div className="me-statement">{currentProblem.statement}</div>

        <div className="me-choices">
          {currentProblem.choices.map(c => (
            <button
              key={c}
              className={`me-choice ${answers[currentProblem.item_id] === c ? 'selected' : ''}`}
              onClick={() => setAnswers(prev => ({ ...prev, [currentProblem.item_id]: c }))}
            >
              {c}
            </button>
          ))}
        </div>
      </div>

      {/* Prev / Next */}
      <div className="me-nav-btns">
        <button
          className="btn-nav"
          onClick={() => setCurrentIdx(i => Math.max(0, i - 1))}
          disabled={currentIdx === 0}
        >
          ← Previous
        </button>
        <button
          className="btn-nav"
          onClick={() => setCurrentIdx(i => Math.min(problems.length - 1, i + 1))}
          disabled={currentIdx === problems.length - 1}
        >
          Next →
        </button>
      </div>
    </div>
  )
}
