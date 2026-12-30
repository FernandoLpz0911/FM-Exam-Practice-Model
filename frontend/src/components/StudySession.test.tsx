import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { api } from '../api'
import type { AnswerOut, NextOut } from '../types'
import StudySession from './StudySession'

const press = (key: string, init = {}, target: Element = document.body) =>
  fireEvent.keyDown(target, { key, ...init })

beforeEach(() => {
  localStorage.clear()
  vi.spyOn(api, 'createSession').mockResolvedValue({ session_id: 1 } as Awaited<ReturnType<typeof api.createSession>>)
  vi.spyOn(api, 'closeSession').mockResolvedValue(undefined as never)
  vi.spyOn(api, 'getConcept').mockRejectedValue(new Error('no notes'))
  vi.spyOn(api, 'getNext').mockResolvedValue({
    item_id: 9, concept_id: 'c', concept_name: 'Topic', is_new_concept: false,
    statement: 'Question text', choices: ['1', '2', '3', '4'],
  } as NextOut)
  vi.spyOn(api, 'postAnswer').mockResolvedValue({
    is_correct: true, correct_answer: '2', solution_steps: [], note: null,
  } as unknown as AnswerOut)
})

afterEach(cleanup)

it('sends one answer when Enter is pressed twice', async () => {
  render(<StudySession />)
  await screen.findByText('Question text')
  press('b')
  press('Enter')
  press('Enter')
  await screen.findByText('✓ Correct')
  expect(vi.mocked(api.postAnswer).mock.calls.map(c => c[1])).toEqual(['2'])
})

it('does not pick C when copying', async () => {
  render(<StudySession />)
  await screen.findByText('Question text')
  press('c', { ctrlKey: true })
  expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Submit' }).disabled).toBe(true)
})

it('Enter on the hint button does not submit', async () => {
  render(<StudySession />)
  await screen.findByText('Question text')
  press('a')
  press('Enter', {}, screen.getByRole('button', { name: 'Hint' }))
  expect(api.postAnswer).not.toHaveBeenCalled()
})
