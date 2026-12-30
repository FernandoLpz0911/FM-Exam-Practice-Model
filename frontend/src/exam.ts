/** Exam FM gives 2.5 hours for 30 questions. Keep in sync with SECONDS_PER_QUESTION in engine/config.py. */
export const SECONDS_PER_QUESTION = 5 * 60

/** Shorter mock exams keep the same pace as the real one. */
export const examSeconds = (questions: number) => questions * SECONDS_PER_QUESTION

export function formatTime(seconds: number): string {
  const h = Math.floor(seconds / 3600)
  const m = Math.floor((seconds % 3600) / 60)
  const s = seconds % 60
  return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}
