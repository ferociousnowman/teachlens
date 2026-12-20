export const apiBase = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '')

export type Stage = { state: 'pending' | 'running' | 'done' | 'failed' | 'skipped'; owner: string; message: string }
export type Lecture = {
  lecture_id: string
  title: string
  status: 'uploading' | 'uploaded' | 'processing' | 'ready' | 'failed'
  duration?: number | null
  stages: Record<string, Stage>
  artifacts: string[]
}
export type Segment = { id: string; start: number; end: number; text: string }
export type Transcript = { segments: Segment[] }
export type Chunk = { chunk_id: string; start: number; end: number; topic?: string | null; text: string }
export type Chunks = { chunks: Chunk[] }
export type TeachingEvent = { id: string; start: number; end: number; type: string; summary: string; target?: { text: string } | null }
export type Events = { events: TeachingEvent[] }
export type Gesture = { id: string; start: number; end: number; label: string }
export type Gestures = { events: Gesture[] }
export type Visual = { frame_id: string; t: number; description: string; equations: { latex: string }[]; regions: { kind: string; text: string }[] }
export type Visuals = { frames: Visual[] }
export type Note = { id: string; start: number; kind: string; text: string }
export type Notes = { notes: Note[] }
export type Frame = { frame_id: string; t: number; reason: string }
export type Frames = { frames: Frame[] }
export type Citation = { start: number; end: number; excerpt: string; frame_id?: string | null; frame_url?: string | null }
export type ChatResponse = { answer: string; answerable: boolean; citations: Citation[] }
export type PublicQuestion = { id: string; type: 'mcq' | 'true_false'; question: string; options: string[]; topic?: string | null }
export type PublicQuiz = { quiz_id: string; lecture_id: string; level: string; questions: PublicQuestion[] }
export type QuizResult = { score: number; total: number; results: { id: string; chosen: number | null; answer: number; correct: boolean; explanation: string; source_time: number }[] }

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) { super(message); this.status = status }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try { response = await fetch(`${apiBase}${path}`, init) }
  catch { throw new ApiError(0, `Cannot reach the API at ${apiBase}. Start the API server and try again.`) }
  if (!response.ok) {
    const body = await response.json().catch(() => ({})) as { detail?: string }
    throw new ApiError(response.status, body.detail || `Request failed (${response.status})`)
  }
  return response.json() as Promise<T>
}

export async function artifact<T>(lectureId: string, name: string): Promise<T | null> {
  try { return await api<T>(`/lectures/${encodeURIComponent(lectureId)}/artifacts/${name}`) }
  catch (error) { if (error instanceof ApiError && error.status === 404) return null; throw error }
}

export const jsonRequest = (body: unknown): RequestInit => ({
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})
