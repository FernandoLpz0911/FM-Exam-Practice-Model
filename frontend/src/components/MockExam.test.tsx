import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { api } from '../api'
import { SECONDS_PER_QUESTION } from '../exam'
import type { MockExamProblem, MockExamResult } from '../types'
import MockExam from './MockExam'

const problem = (id: number): MockExamProblem => ({
  item_id: id, concept_id: `c${id}`, concept_name: `Topic ${id}`, category: 'general',
  statement: `Question text ${id}`, choices: ['1', '2', '3', '4'],
})

const RESULT = {
  score: 0.5, n_correct: 1, n_total: 2, elapsed_s: 60, by_category: {}, results: [],
} as MockExamResult

const click = (name: string | RegExp) => fireEvent.click(screen.getByRole('button', { name }))
const flush = () => act(() => vi.advanceTimersByTimeAsync(0))

async function start() {
  const view = render(<MockExam />)
  click('Start Exam')
  await flush()
  return view
}

beforeEach(() => {
  sessionStorage.clear()
  vi.useFakeTimers()
  vi.spyOn(api, 'startMockExam').mockResolvedValue({ session_id: 3, problems: [problem(1), problem(2)] })
  vi.spyOn(api, 'gradeMockExam').mockResolvedValue(RESULT)
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

it('shows a time limit at the pace of the real exam', () => {
  render(<MockExam />)
  expect(screen.getByText(/Time limit/).textContent).toContain(SECONDS_PER_QUESTION === 300 ? '2:30:00' : '3:00:00')
})

it('keeps the exam and the clock after a refresh', async () => {
  const { unmount } = await start()
  click('2')
  click('Next →')
  unmount()
  vi.setSystemTime(Date.now() + 60_000)
  render(<MockExam />)
  screen.getByText('Question text 2')
  screen.getByText(/1 answered/)
  screen.getByText(SECONDS_PER_QUESTION === 300 ? '0:09:00' : '0:11:00')
})

it('submits by itself when time runs out, even if the tab was asleep', async () => {
  await start()
  click('3')
  vi.setSystemTime(Date.now() + 10 * SECONDS_PER_QUESTION * 1000)
  await act(() => vi.advanceTimersByTimeAsync(1000))
  expect(api.gradeMockExam).toHaveBeenCalledTimes(1)
  expect(api.gradeMockExam).toHaveBeenCalledWith(
    3,
    [{ item_id: 1, user_answer: '3' }, { item_id: 2, user_answer: '' }],
    2 * SECONDS_PER_QUESTION,
  )
  expect(sessionStorage.length).toBe(0)
})

it('asks before submitting with blanks', async () => {
  await start()
  click('Submit Exam')
  expect(api.gradeMockExam).not.toHaveBeenCalled()
  click('Submit with 2 blank?')
  await flush()
  expect(api.gradeMockExam).toHaveBeenCalledTimes(1)
})

it('keeps the answers when grading fails, so it can be tried again', async () => {
  vi.mocked(api.gradeMockExam).mockRejectedValueOnce(new Error('offline'))
  await start()
  click('4')
  click('Submit Exam')
  click('Submit with 1 blank?')
  await flush()
  click('Try submitting again')
  await flush()
  expect(vi.mocked(api.gradeMockExam).mock.calls[1][1][0].user_answer).toBe('4')
  screen.getByText('50%')
})
