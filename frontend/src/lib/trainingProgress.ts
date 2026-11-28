/**
 * ChessDNA AI — Step 42: device-local practice progress.
 *
 * Stores only user-scoped exercise identifiers, a version signature,
 * attempt outcomes and timestamps. Never stores access tokens or PGN text.
 * No claim of cloud sync: clearing browser data removes this history.
 */

export type PracticeOutcome = 'matched' | 'different' | 'revealed'

export interface ExerciseProgress {
  signature: string
  attempts: number
  matches: number
  reveals: number
  lastOutcome: PracticeOutcome
  updatedAt: string
}

export interface PracticeEvent {
  puzzleId: string
  signature: string
  outcome: PracticeOutcome
  at: string
  moveSan: string | null
}

export interface TrainingProgress {
  version: 1
  userId: string
  exercises: Record<string, ExerciseProgress>
  history: PracticeEvent[]
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const STORAGE_PREFIX = 'chessdna:training:v1:'
const MAX_RECORDS = 300
const MAX_HISTORY = 80
const MAX_STORAGE_BYTES = 128_000
const OUTCOMES = new Set<PracticeOutcome>(['matched', 'different', 'revealed'])
const PUZZLE_ID = /^[0-9a-f-]{36}:[1-9]\d{0,3}$/i
const SIGNATURE = /^[a-f0-9]{8}-\d{1,5}$/i

export function emptyTrainingProgress(userId: string): TrainingProgress {
  return { version: 1, userId, exercises: {}, history: [] }
}

/** Stable identifier for the *version of the exercise*, not only game/ply. */
export function exerciseSignature(gameId: string, ply: number, beforeFen: string, bestUci: string): string {
  const key = `${gameId}|${ply}|${beforeFen}|${bestUci}`
  let hash = 0x811c9dc5
  for (let i = 0; i < key.length; i++) {
    hash ^= key.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193)
  }
  return `${(hash >>> 0).toString(16).padStart(8, '0')}-${key.length}`
}

function validDate(value: unknown): value is string {
  return typeof value === 'string' && value.length <= 30 && !Number.isNaN(Date.parse(value))
}

function nonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 && value <= 100_000
}

function obj(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null
}

/** Treat saved browser data as untrusted; never trust the stored owner ID. */
export function parseTrainingProgress(input: unknown, userId: string): TrainingProgress {
  const blank = emptyTrainingProgress(userId)
  if (!UUID.test(userId)) return blank
  const data = obj(input)
  if (!data || data.version !== 1 || data.userId !== userId) return blank
  const raw = obj(data.exercises)
  if (raw) {
    for (const [id, value] of Object.entries(raw).slice(-MAX_RECORDS)) {
      const entry = obj(value)
      if (!PUZZLE_ID.test(id) || !entry || typeof entry.signature !== 'string' || !SIGNATURE.test(entry.signature)) continue
      if (!nonNegative(entry.attempts) || !nonNegative(entry.matches) || !nonNegative(entry.reveals)) continue
      if (entry.matches > entry.attempts || !OUTCOMES.has(entry.lastOutcome as PracticeOutcome) || !validDate(entry.updatedAt)) continue
      blank.exercises[id] = {
        signature: entry.signature,
        attempts: entry.attempts,
        matches: entry.matches,
        reveals: entry.reveals,
        lastOutcome: entry.lastOutcome as PracticeOutcome,
        updatedAt: entry.updatedAt,
      }
    }
  }
  if (Array.isArray(data.history)) {
    blank.history = data.history.slice(-MAX_HISTORY).flatMap((value): PracticeEvent[] => {
      const event = obj(value)
      if (!event || typeof event.puzzleId !== 'string' || !PUZZLE_ID.test(event.puzzleId)) return []
      if (typeof event.signature !== 'string' || !SIGNATURE.test(event.signature)) return []
      if (!OUTCOMES.has(event.outcome as PracticeOutcome) || !validDate(event.at)) return []
      if (event.moveSan !== null && (typeof event.moveSan !== 'string' || event.moveSan.length > 16)) return []
      return [{
        puzzleId: event.puzzleId,
        signature: event.signature,
        outcome: event.outcome as PracticeOutcome,
        at: event.at,
        moveSan: event.moveSan as string | null,
      }]
    })
  }
  return blank
}

export function loadTrainingProgress(userId: string): TrainingProgress {
  if (!UUID.test(userId)) return emptyTrainingProgress(userId)
  try {
    const raw = window.localStorage.getItem(`${STORAGE_PREFIX}${userId}`)
    if (!raw || raw.length > MAX_STORAGE_BYTES) return emptyTrainingProgress(userId)
    return parseTrainingProgress(JSON.parse(raw) as unknown, userId)
  } catch {
    // Disabled, full or corrupted local storage must not break training.
    return emptyTrainingProgress(userId)
  }
}

/** Returns false when the browser did not permit persistent storage. */
export function saveTrainingProgress(progress: TrainingProgress): boolean {
  if (!UUID.test(progress.userId)) return false
  try {
    const encoded = JSON.stringify(progress)
    if (encoded.length > MAX_STORAGE_BYTES) return false
    window.localStorage.setItem(`${STORAGE_PREFIX}${progress.userId}`, encoded)
    return true
  } catch {
    return false
  }
}

export function eraseTrainingProgress(userId: string): boolean {
  if (!UUID.test(userId)) return false
  try {
    window.localStorage.removeItem(`${STORAGE_PREFIX}${userId}`)
    return true
  } catch {
    return false
  }
}

export function recordPracticeEvent(
  progress: TrainingProgress,
  puzzleId: string,
  signature: string,
  outcome: PracticeOutcome,
  moveSan: string | null = null,
  when: string = new Date().toISOString(),
): TrainingProgress {
  if (!UUID.test(progress.userId) || !PUZZLE_ID.test(puzzleId) || !SIGNATURE.test(signature) || !OUTCOMES.has(outcome)) return progress
  const previous = progress.exercises[puzzleId]
  const current: ExerciseProgress = previous?.signature === signature ? previous : {
    signature, attempts: 0, matches: 0, reveals: 0, lastOutcome: outcome, updatedAt: when,
  }
  const updated: ExerciseProgress = {
    ...current,
    attempts: Math.min(100_000, current.attempts + (outcome === 'revealed' ? 0 : 1)),
    matches: Math.min(100_000, current.matches + (outcome === 'matched' ? 1 : 0)),
    reveals: Math.min(100_000, current.reveals + (outcome === 'revealed' ? 1 : 0)),
    lastOutcome: outcome,
    updatedAt: when,
  }
  const exercises = { ...progress.exercises, [puzzleId]: updated }
  const allIds = Object.keys(exercises)
  if (allIds.length > MAX_RECORDS) {
    allIds.sort((a, b) => exercises[a].updatedAt.localeCompare(exercises[b].updatedAt))
    for (const id of allIds.slice(0, allIds.length - MAX_RECORDS)) delete exercises[id]
  }
  const safeSan = typeof moveSan === 'string' ? moveSan.slice(0, 16) : null
  const history = [...progress.history, { puzzleId, signature, outcome, at: when, moveSan: safeSan }].slice(-MAX_HISTORY)
  return { version: 1, userId: progress.userId, exercises, history }
}
