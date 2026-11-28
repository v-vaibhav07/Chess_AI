/**
 * ChessDNA AI — Step 39: verified principal-variation replay.
 *
 * The only authoritative input is the saved, pre-move Stockfish PV (UCI).
 * Every step is replayed with chess.js from the selected PGN position.
 * If a continuation is absent, malformed, inconsistent with the saved
 * best move, or illegal, we never invent an opponent reply.
 *
 * This module is pure: no engine calls, network access, or database writes.
 */
import { Chess } from 'chess.js'
import type { Move, Square } from 'chess.js'
import type { PositionLesson } from './positionCoach'

export interface VerifiedVariationMove {
  uci: string
  san: string
  label: string
  fenAfter: string
  playedBy: 'white' | 'black'
  captured: boolean
  gaveCheck: boolean
  checkmate: boolean
}

export interface VerifiedVariation {
  source: 'saved_principal_variation' | 'verified_best_move_only'
  startFen: string
  moves: VerifiedVariationMove[]
  warning: string | null
  truncated: boolean
}

type Data = Record<string, unknown>
const UCI = /^[a-h][1-8][a-h][1-8][qrbn]?$/
const MAX_VARIATION_PLIES = 8

function asObject(value: unknown): Data | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Data : null
}

function parseLine(value: unknown): string[] | null {
  let tokens: unknown[]
  if (Array.isArray(value)) {
    tokens = value
  } else if (typeof value === 'string' && value.length <= 512) {
    tokens = value.trim().split(/\s+/)
  } else {
    return null
  }
  if (!tokens.length || tokens.length > 64 || !tokens.every((x) => typeof x === 'string' && UCI.test(x))) {
    return null
  }
  return tokens as string[]
}

/** Only a BEFORE-move PV can be compared with the played move. */
function savedPreMoveLine(storedMove: unknown): { line: string[] | null; present: boolean } {
  const entry = asObject(storedMove)
  const before = asObject(entry?.evaluation_before) ?? asObject(entry?.before_evaluation)
  for (const container of [before, entry]) {
    if (!container) continue
    for (const key of ['principal_variation_uci', 'pv_uci', 'principal_variation']) {
      if (Object.prototype.hasOwnProperty.call(container, key)) {
        return { line: parseLine(container[key]), present: true }
      }
    }
  }
  return { line: null, present: false }
}

function moveNumber(fen: string): string {
  const fields = fen.split(' ')
  const full = Number(fields[5])
  const count = Number.isSafeInteger(full) && full > 0 ? full : 1
  return `${count}${fields[1] === 'b' ? '...' : '.'}`
}

/**
 * Strictly validate a SAVED Stockfish principal variation from a PGN position.
 * If no trustworthy multi-move line is stored, show at most the single
 * previously validated Stockfish suggestion; never manufacture replies.
 */
export function buildVerifiedVariation(
  played: Move | null,
  storedMove: unknown,
  lesson: PositionLesson | null,
): VerifiedVariation | null {
  if (!played || !lesson?.alternative || lesson.warning || !UCI.test(lesson.alternative.uci)) return null
  if (`${played.from}${played.to}${played.promotion ?? ''}` !== lesson.played.uci) return null
  try {
    const checked = new Chess(played.before)
    const alt = checked.move({
      from: lesson.alternative.uci.slice(0, 2) as Square,
      to: lesson.alternative.uci.slice(2, 4) as Square,
      ...(lesson.alternative.uci.length === 5 ? { promotion: lesson.alternative.uci[4] } : {}),
    })
    if (!alt || checked.fen() !== lesson.alternative.afterFen) return null
  } catch {
    return null
  }

  const saved = savedPreMoveLine(storedMove)
  let candidate = saved.line
  let source: VerifiedVariation['source'] = 'saved_principal_variation'
  let warning: string | null = null

  if (!candidate || candidate[0] !== lesson.alternative.uci) {
    source = 'verified_best_move_only'
    candidate = [lesson.alternative.uci]
    warning = saved.present
      ? 'The stored continuation is invalid or does not start with the saved best move. Only the verified first move is shown.'
      : 'No multi-move Stockfish continuation was saved for this decision. Only the verified first move is available.'
  }

  const startFen = played.before
  let board: Chess
  try {
    board = new Chess(startFen)
  } catch {
    return null
  }

  const truncated = candidate.length > MAX_VARIATION_PLIES
  const moves: VerifiedVariationMove[] = []
  for (const uci of candidate.slice(0, MAX_VARIATION_PLIES)) {
    const beforeFen = board.fen()
    try {
      const move = board.move({
        from: uci.slice(0, 2) as Square,
        to: uci.slice(2, 4) as Square,
        ...(uci.length === 5 ? { promotion: uci[4] } : {}),
      })
      if (!move) throw new Error('Illegal saved move')
      moves.push({
        uci,
        san: move.san,
        label: `${moveNumber(beforeFen)} ${move.san}`,
        fenAfter: board.fen(),
        playedBy: move.color === 'w' ? 'white' : 'black',
        captured: Boolean(move.captured),
        gaveCheck: board.isCheck(),
        checkmate: board.isCheckmate(),
      })
    } catch {
      if (!moves.length) return null
      warning = 'The saved continuation contained an illegal move. Replay stops at the last verified legal position.'
      break
    }
  }

  if (!moves.length) return null
  return { source, startFen, moves, warning, truncated }
}

/** Index 0 is the position before the candidate move. */
export function variationFen(line: VerifiedVariation, step: number): string | null {
  if (!Number.isSafeInteger(step) || step < 0 || step > line.moves.length) return null
  return step === 0 ? line.startFen : line.moves[step - 1].fenAfter
}
