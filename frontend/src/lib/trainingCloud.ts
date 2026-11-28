/**
 * ChessDNA AI — Step 44: authenticated cloud training synchronization.
 *
 * FastAPI owns the database. Browser data is only a resilient local copy.
 * GET + revision-checked PUT ensures updates never blindly overwrite a
 * newer server revision. We reconcile account-scoped events conservatively.
 * Exercise counts can undercount older concurrent events if both histories
 * were truncated; we never claim transactionally exact lifetime totals.
 *
 * No credentials, access tokens, PGNs, or board positions are persisted here.
 */
import { useEffect, useRef, useState } from 'react'
import type { Session } from '@supabase/supabase-js'
import { apiBaseUrl } from './supabase'
import {
  emptyTrainingProgress, eraseTrainingProgress, loadTrainingProgress,
  parseTrainingProgress, recordPracticeEvent, saveTrainingProgress,
} from './trainingProgress'
import type { PracticeOutcome, PracticeEvent, TrainingProgress, ExerciseProgress } from './trainingProgress'

type CloudResponse = { progress: TrainingProgress; revision: number }
export type CloudSyncStatus = 'checking' | 'syncing' | 'synced' | 'offline' | 'conflict' | 'clearing'
const MAX_HISTORY = 80
const MAX_EXERCISES = 300
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

export class TrainingCloudError extends Error {
  readonly statusCode: number
  constructor(statusCode: number, message: string) {
    super(message)
    this.name = 'TrainingCloudError'
    this.statusCode = statusCode
  }
}

function recordObject(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown> : null
}

async function cloudRequest(
  session: Session,
  method: 'GET' | 'PUT',
  body?: { progress: TrainingProgress; expected_revision: number },
  signal?: AbortSignal,
): Promise<CloudResponse> {
  let response: Response
  try {
    response = await fetch(`${apiBaseUrl}/api/v1/training/progress`, {
      method,
      cache: 'no-store',
      signal,
      headers: {
        Authorization: `Bearer ${session.access_token}`,
        ...(body ? { 'Content-Type': 'application/json' } : {}),
      },
      ...(body ? { body: JSON.stringify(body) } : {}),
    })
  } catch (cause) {
    if (signal?.aborted) throw cause
    throw new TrainingCloudError(0, 'Cannot reach training cloud storage. Progress is still saved locally.')
  }
  const data: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    const fallback = response.status === 409
      ? 'Cloud progress changed on another device. Retrying with the latest revision.'
      : response.status === 401
        ? 'Your login session expired. Sign in again to sync.'
        : response.status === 403
          ? 'This account cannot access the requested training history.'
          : response.status === 413
            ? 'Training history is too large to store in the cloud.'
            : `Cloud sync failed (HTTP ${response.status}). Local progress is retained.`
    throw new TrainingCloudError(response.status, fallback)
  }
  const value = recordObject(data)
  const raw = recordObject(value?.progress)
  if (!value || !raw || !Number.isSafeInteger(value.revision) || (value.revision as number) < 0
    || raw.version !== 1 || raw.userId !== session.user.id
    || !recordObject(raw.exercises) || !Array.isArray(raw.history)) {
    throw new TrainingCloudError(0, 'The server returned an invalid account-scoped training record.')
  }
  const parsed = parseTrainingProgress(raw, session.user.id)
  // Invalid cloud data must not be silently replaced by a blank record.
  if (Object.keys(parsed.exercises).length !== Object.keys(raw.exercises as object).length
    || parsed.history.length !== (raw.history as unknown[]).length) {
    throw new TrainingCloudError(0, 'Cloud training records failed validation; no changes were written.')
  }
  return { progress: parsed, revision: value.revision as number }
}

export function fetchCloudTraining(session: Session, signal?: AbortSignal): Promise<CloudResponse> {
  return cloudRequest(session, 'GET', undefined, signal)
}

export function saveCloudTraining(
  session: Session, progress: TrainingProgress, expectedRevision: number,
  signal?: AbortSignal,
): Promise<CloudResponse> {
  if (!UUID.test(session.user.id) || progress.userId !== session.user.id) {
    throw new TrainingCloudError(403, 'Refusing to save progress for another account.')
  }
  return cloudRequest(session, 'PUT', { progress, expected_revision: expectedRevision }, signal)
}

function eventKey(event: PracticeEvent): string {
  return `${event.puzzleId}|${event.signature}|${event.outcome}|${event.at}|${event.moveSan ?? ''}`
}

/** Cloud is the reference copy; bring in local events not already recorded. */
export function mergeTrainingProgress(local: TrainingProgress, cloud: TrainingProgress): TrainingProgress {
  if (local.userId !== cloud.userId || !UUID.test(local.userId)) {
    throw new Error('Cannot merge progress belonging to different accounts.')
  }
  const cloudKeys = new Set(cloud.history.map(eventKey))
  const unseen = local.history.filter((event) => !cloudKeys.has(eventKey(event)))
  const combinedHistory = [...cloud.history, ...unseen]
  const byKey = new Map<string, PracticeEvent>()
  for (const event of combinedHistory) byKey.set(eventKey(event), event)
  const history = [...byKey.values()]
    .sort((a, b) => a.at.localeCompare(b.at) || eventKey(a).localeCompare(eventKey(b)))
    .slice(-MAX_HISTORY)

  const exercises: Record<string, ExerciseProgress> = { ...cloud.exercises }
  for (const [id, item] of Object.entries(local.exercises)) {
    const existing = exercises[id]
    if (!existing) { exercises[id] = { ...item }; continue }
    if (existing.signature !== item.signature) {
      if (item.updatedAt > existing.updatedAt) exercises[id] = { ...item }
      continue
    }
    const additions = unseen.filter((event) => event.puzzleId === id && event.signature === item.signature)
    const extraAttempts = additions.filter((event) => event.outcome !== 'revealed').length
    const extraMatches = additions.filter((event) => event.outcome === 'matched').length
    const extraReveals = additions.filter((event) => event.outcome === 'revealed').length
    const attempts = Math.min(100_000, Math.max(item.attempts, existing.attempts + extraAttempts))
    exercises[id] = {
      ...existing,
      attempts,
      matches: Math.min(attempts, Math.max(item.matches, existing.matches + extraMatches)),
      reveals: Math.min(100_000, Math.max(item.reveals, existing.reveals + extraReveals)),
      lastOutcome: item.updatedAt > existing.updatedAt ? item.lastOutcome : existing.lastOutcome,
      updatedAt: item.updatedAt > existing.updatedAt ? item.updatedAt : existing.updatedAt,
    }
  }
  const ids = Object.keys(exercises)
  if (ids.length > MAX_EXERCISES) {
    ids.sort((a, b) => exercises[a].updatedAt.localeCompare(exercises[b].updatedAt))
    for (const id of ids.slice(0, ids.length - MAX_EXERCISES)) delete exercises[id]
  }
  return { version: 1, userId: local.userId, exercises, history }
}

function sameProgress(a: TrainingProgress, b: TrainingProgress): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

/** Fetch again on revision conflicts. Never issue a blind overwrite. */
async function reconcile(
  session: Session, getLocal: () => TrainingProgress, signal: AbortSignal,
): Promise<CloudResponse> {
  for (let attempt = 0; attempt < 3; attempt++) {
    const cloud = await fetchCloudTraining(session, signal)
    const merged = mergeTrainingProgress(getLocal(), cloud.progress)
    if (sameProgress(merged, cloud.progress)) return cloud
    try {
      return await saveCloudTraining(session, merged, cloud.revision, signal)
    } catch (error) {
      if (error instanceof TrainingCloudError && error.statusCode === 409) continue
      throw error
    }
  }
  throw new TrainingCloudError(409, 'Training was updated on another device repeatedly. Retry cloud sync.')
}

type SyncContext = {
  userId: string
  alive: boolean
  busy: boolean
  pending: boolean
  clearing: boolean
  inFlight: Promise<void> | null
  requestSync: () => void
  controller: AbortController
}

/** Local-first, account-scoped state with revision-safe cloud reconciliation. */
export function useTrainingCloudProgress(session: Session) {
  const userId = session.user.id
  const [stored, setStored] = useState<TrainingProgress>(() => loadTrainingProgress(userId))
  const [status, setStatus] = useState<CloudSyncStatus>('checking')
  const [message, setMessage] = useState('Checking saved training progress…')
  const [storageFailed, setStorageFailed] = useState(false)
  const latest = useRef<TrainingProgress>(stored)
  const context = useRef<SyncContext | null>(null)

  useEffect(() => {
    const initial = loadTrainingProgress(userId)
    latest.current = initial
    setStored(initial)
    setStorageFailed(false)
    setStatus('checking')
    setMessage('Checking cloud progress…')
    const ctx: SyncContext = {
      userId, alive: true, busy: false, pending: false, clearing: false,
      inFlight: null, requestSync: () => undefined, controller: new AbortController(),
    }
    context.current = ctx
    ctx.requestSync = () => {
      if (!ctx.alive || ctx.clearing) return
      ctx.pending = true
      if (ctx.busy) return
      ctx.busy = true
      const runner = async () => {
        while (ctx.alive && ctx.pending && !ctx.clearing) {
          ctx.pending = false
          setStatus('syncing')
          setMessage('Syncing your training history…')
          try {
            const remote = await reconcile(session, () => latest.current, ctx.controller.signal)
            if (!ctx.alive) break
            const combined = mergeTrainingProgress(latest.current, remote.progress)
            latest.current = combined
            setStored(combined)
            setStorageFailed(!saveTrainingProgress(combined))
            // A practice event may have occurred while the HTTP request was running.
            if (!sameProgress(combined, remote.progress)) ctx.pending = true
            if (!ctx.pending) {
              setStatus('synced')
              setMessage('Training history synced to your account.')
            }
          } catch (cause) {
            if (!ctx.alive) break
            const conflict = cause instanceof TrainingCloudError && cause.statusCode === 409
            setStatus(conflict ? 'conflict' : 'offline')
            setMessage(cause instanceof Error ? cause.message : 'Cloud sync failed. Local progress is retained.')
            ctx.pending = false
          }
        }
      }
      const promise = runner()
      ctx.inFlight = promise
      void promise.finally(() => {
        ctx.busy = false
        if (ctx.inFlight === promise) ctx.inFlight = null
        if (ctx.alive && ctx.pending && !ctx.clearing) ctx.requestSync()
      })
    }
    ctx.requestSync()
    return () => {
      ctx.alive = false
      ctx.controller.abort()
      if (context.current === ctx) context.current = null
    }
  }, [userId, session.access_token])

  const progress = stored.userId === userId ? stored : emptyTrainingProgress(userId)

  function record(puzzleId: string, signature: string, outcome: PracticeOutcome, san: string | null) {
    if (!UUID.test(userId)) return
    const ctx = context.current
    if (ctx?.clearing) return
    const current = latest.current.userId === userId ? latest.current : loadTrainingProgress(userId)
    const next = recordPracticeEvent(current, puzzleId, signature, outcome, san)
    latest.current = next
    setStored(next)
    setStorageFailed(!saveTrainingProgress(next))
    if (ctx?.userId === userId) ctx.requestSync()
  }

  async function clearEverywhere(): Promise<boolean> {
    const ctx = context.current
    if (!ctx || ctx.userId !== userId || !ctx.alive || ctx.clearing) return false
    ctx.clearing = true
    setStatus('clearing')
    setMessage('Clearing training history on this account…')
    try {
      if (ctx.inFlight) await ctx.inFlight
      for (let attempt = 0; attempt < 3; attempt++) {
        const remote = await fetchCloudTraining(session, ctx.controller.signal)
        try {
          const empty = emptyTrainingProgress(userId)
          await saveCloudTraining(session, empty, remote.revision, ctx.controller.signal)
          if (!ctx.alive) return false
          latest.current = empty
          setStored(empty)
          // If deletion is blocked, writing the empty document is a safe fallback.
          const localCleared = eraseTrainingProgress(userId) || saveTrainingProgress(empty)
          setStorageFailed(!localCleared)
          setStatus(localCleared ? 'synced' : 'offline')
          setMessage(localCleared
            ? 'Local and cloud training history cleared.'
            : "Cloud history cleared, but browser storage could not be reset. Clear this site's stored data before syncing again.")
          return true
        } catch (cause) {
          if (cause instanceof TrainingCloudError && cause.statusCode === 409) continue
          throw cause
        }
      }
      throw new TrainingCloudError(409, 'Another device changed training history. Try clearing again.')
    } catch (cause) {
      if (ctx.alive) {
        setStatus('offline')
        setMessage(cause instanceof Error ? cause.message : 'Could not clear training history; your data was kept.')
      }
      return false
    } finally {
      ctx.clearing = false
      ctx.pending = false
    }
  }

  return {
    progress, status, message, storageFailed,
    record, clearEverywhere,
    retrySync: () => context.current?.requestSync(),
  }
}
