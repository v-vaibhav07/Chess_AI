
/**
 * ChessDNA AI — Step 32: Authenticated background review job client.
 *
 * Only the job UUID is kept in sessionStorage to recover polling after
 * a page refresh. Supabase access tokens are never persisted here.
 *
 * This module calls the owner-scoped FastAPI endpoints,
 * never direct database tables.
 */

import type { Session } from '@supabase/supabase-js'
import { apiBaseUrl } from './supabase'

// ============================================================
// Constants
// ============================================================

const UUID =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

// ============================================================
// Types
// ============================================================

export type ReviewJobStatus =
  | 'queued'
  | 'running'
  | 'succeeded'
  | 'failed'

export interface ReviewJob {
  job_id: string
  game_id: string
  status: ReviewJobStatus

  total_positions: number | null
  completed_positions: number
  progress_percent: number

  analyzed_plies: number | null
  positions_evaluated: number | null

  fingerprint_id: string | null
  error: string | null
}

// ============================================================
// Custom API Error
// ============================================================

export class ReviewJobApiError extends Error {
  readonly statusCode: number

  constructor(statusCode: number, message: string) {
    super(message)

    this.name = 'ReviewJobApiError'
    this.statusCode = statusCode

    Object.setPrototypeOf(
      this,
      ReviewJobApiError.prototype,
    )
  }
}

// ============================================================
// Validation Helpers
// ============================================================

function obj(
  value: unknown,
): Record<string, unknown> | null {
  if (
    value !== null &&
    typeof value === 'object' &&
    !Array.isArray(value)
  ) {
    return value as Record<string, unknown>
  }

  return null
}

function nullableCount(
  value: unknown,
): number | null {
  return (
    typeof value === 'number' &&
    Number.isSafeInteger(value) &&
    value >= 0
  )
    ? value
    : null
}

function nullableProgress(
  value: unknown,
): number | null {
  return (
    typeof value === 'number' &&
    Number.isFinite(value) &&
    value >= 0 &&
    value <= 100
  )
    ? value
    : null
}

// ============================================================
// Parse Backend Job Response
// ============================================================

function parseJob(input: unknown): ReviewJob {
  const data = obj(input)

  const statuses: ReviewJobStatus[] = [
    'queued',
    'running',
    'succeeded',
    'failed',
  ]

  if (
    !data ||
    typeof data.job_id !== 'string' ||
    !UUID.test(data.job_id) ||
    typeof data.game_id !== 'string' ||
    !UUID.test(data.game_id) ||
    typeof data.status !== 'string' ||
    !statuses.includes(
      data.status as ReviewJobStatus,
    )
  ) {
    throw new Error(
      'The backend returned an invalid analysis-job status.',
    )
  }

  const completed = nullableCount(
    data.completed_positions,
  )

  const percentage = nullableProgress(
    data.progress_percent,
  )

  const total = nullableCount(
    data.total_positions,
  )

  if (
    completed === null ||
    percentage === null ||
    (total !== null && completed > total)
  ) {
    throw new Error(
      'The backend returned invalid review progress.',
    )
  }

  return {
    job_id: data.job_id,
    game_id: data.game_id,
    status: data.status as ReviewJobStatus,

    total_positions: total,
    completed_positions: completed,
    progress_percent: percentage,

    analyzed_plies: nullableCount(
      data.analyzed_plies,
    ),

    positions_evaluated: nullableCount(
      data.positions_evaluated,
    ),

    fingerprint_id:
      typeof data.fingerprint_id === 'string' &&
      UUID.test(data.fingerprint_id)
        ? data.fingerprint_id
        : null,

    error:
      typeof data.error === 'string' &&
      data.error.length <= 250
        ? data.error
        : null,
  }
}

// ============================================================
// HTTP Error Messages
// ============================================================

function httpMessage(
  status: number,
  payload: unknown,
): string {
  if (status === 401) {
    return (
      'Your session expired. ' +
      'Please sign out and sign in again.'
    )
  }

  if (status === 404) {
    return (
      'This review or game was not found. ' +
      'The server may have restarted.'
    )
  }

  if (status === 409) {
    return (
      'A Stockfish review is already active ' +
      'on this development server. ' +
      'Try again when it finishes.'
    )
  }

  if (status === 413) {
    return 'This saved game exceeds the allowed PGN size.'
  }

  if (status === 422) {
    return (
      'The player name or saved game ' +
      'could not be validated.'
    )
  }

  if (status === 503) {
    return (
      'The analysis service or database is unavailable. ' +
      'Check FastAPI.'
    )
  }

  const detail = obj(payload)?.detail

  if (
    typeof detail === 'string' &&
    detail.length < 180
  ) {
    return detail
  }

  return `Review request failed (HTTP ${status}).`
}

// ============================================================
// Authenticated HTTP Request
// ============================================================

async function jobRequest(
  session: Session,
  path: string,
  init: RequestInit = {},
): Promise<ReviewJob> {
  let response: Response

  try {
    response = await fetch(
      `${apiBaseUrl}${path}`,
      {
        ...init,

        headers: {
          ...init.headers,
          Authorization:
            `Bearer ${session.access_token}`,
        },
      },
    )
  } catch (error) {
    if (init.signal?.aborted) {
      throw error
    }

    throw new Error(
      'Cannot reach FastAPI on port 8000. ' +
      'Check that the backend is running.',
    )
  }

  const data: unknown = await response
    .json()
    .catch(() => null)

  if (!response.ok) {
    throw new ReviewJobApiError(
      response.status,
      httpMessage(response.status, data),
    )
  }

  return parseJob(data)
}

// ============================================================
// Start Full-Game Analysis
// ============================================================

export async function startReviewJob(
  session: Session,
  gameId: string,
  playerName: string,
): Promise<ReviewJob> {
  if (
    !UUID.test(gameId) ||
    !playerName.trim()
  ) {
    throw new Error(
      'Select a valid saved game and player.',
    )
  }

  const job = await jobRequest(
    session,
    '/api/v1/analysis/jobs',
    {
      method: 'POST',

      headers: {
        'Content-Type': 'application/json',
      },

      body: JSON.stringify({
        game_id: gameId,
        player_name: playerName.trim(),
      }),
    },
  )

  if (
    job.game_id.toLowerCase() !==
    gameId.toLowerCase()
  ) {
    throw new Error(
      'The server started a review for the wrong game.',
    )
  }

  return job
}

// ============================================================
// Fetch Analysis Job Progress
// ============================================================

export async function fetchReviewJob(
  session: Session,
  jobId: string,
  signal?: AbortSignal,
): Promise<ReviewJob> {
  if (!UUID.test(jobId)) {
    throw new Error(
      'Invalid saved review job identifier.',
    )
  }

  return jobRequest(
    session,
    `/api/v1/analysis/jobs/${encodeURIComponent(jobId)}`,
    {
      signal,
    },
  )
}

// ============================================================
// Job Recovery Storage
// ============================================================

function storageKey(
  userId: string,
  gameId: string,
): string {
  return (
    `chessdna:review-job:${userId}:${gameId}`
  )
}

// ============================================================
// Recall Stored Job
// ============================================================

export function recallReviewJob(
  userId: string,
  gameId: string,
): string | null {
  if (
    !UUID.test(userId) ||
    !UUID.test(gameId)
  ) {
    return null
  }

  try {
    const stored = window.sessionStorage.getItem(
      storageKey(userId, gameId),
    )

    return (
      stored &&
      UUID.test(stored)
    )
      ? stored
      : null
  } catch {
    // Incognito mode or browser storage restrictions.
    return null
  }
}

// ============================================================
// Remember Active Job
// ============================================================

export function rememberReviewJob(
  userId: string,
  gameId: string,
  jobId: string,
): void {
  if (
    !UUID.test(userId) ||
    !UUID.test(gameId) ||
    !UUID.test(jobId)
  ) {
    return
  }

  try {
    window.sessionStorage.setItem(
      storageKey(userId, gameId),
      jobId,
    )
  } catch {
    // Browser storage is optional.
  }
}

// ============================================================
// Forget Completed or Failed Job
// ============================================================

export function forgetReviewJob(
  userId: string,
  gameId: string,
  jobId: string,
): void {
  try {
    const key = storageKey(
      userId,
      gameId,
    )

    const stored =
      window.sessionStorage.getItem(key)

    if (stored === jobId) {
      window.sessionStorage.removeItem(key)
    }
  } catch {
    // Browser storage is optional.
  }
}
