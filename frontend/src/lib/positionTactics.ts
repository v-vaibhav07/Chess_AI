/**
 * ChessDNA AI — Step 40: verified, immediate tactical comparison.
 *
 * Uses only the PGN position, the validated saved engine alternative, and
 * chess.js legal move generation. No Stockfish calls or made-up variations.
 *
 * Captures/checks in the response are POSSIBLE LEGAL replies, not predictions,
 * forced threats, or engine-ranked recommendations.
 */
import { Chess } from 'chess.js'
import type { Move, Square } from 'chess.js'
import type { PositionLesson } from './positionCoach'
import type { VerifiedVariation } from './variationCoach'

export interface ReplySample {
  san: string
  isCapture: boolean
  givesCheck: boolean
}

export interface TacticalBranch {
  move: string
  materialChange: number
  materialBalance: number
  givesCheck: boolean
  isCheckmate: boolean
  isStalemate: boolean
  legalReplyCount: number
  possibleChecks: number
  possibleCaptures: number
  checkSamples: ReplySample[]
  captureSamples: ReplySample[]
}

export interface TacticalComparison {
  played: TacticalBranch
  alternative: TacticalBranch
  savedEngineReply: string | null
  caveat: string
}

const MATERIAL: Record<string, number> = {
  p: 1, n: 3, b: 3, r: 5, q: 9, k: 0,
}
const UCI = /^[a-h][1-8][a-h][1-8][qrbn]?$/

function balance(board: Chess, color: 'w' | 'b'): number {
  let value = 0
  for (const rank of board.board()) {
    for (const piece of rank) {
      if (!piece) continue
      const points = MATERIAL[piece.type] ?? 0
      value += piece.color === color ? points : -points
    }
  }
  return value
}

function applyUci(board: Chess, uci: string): Move | null {
  if (!UCI.test(uci)) return null
  try {
    return board.move({
      from: uci.slice(0, 2) as Square,
      to: uci.slice(2, 4) as Square,
      ...(uci.length === 5 ? { promotion: uci[4] } : {}),
    })
  } catch {
    return null
  }
}

function branch(
  position: string,
  uci: string,
  expectedFen: string,
  actor: 'w' | 'b',
): TacticalBranch | null {
  try {
    const board = new Chess(position)
    if (board.fen().split(' ')[1] !== actor) return null
    const before = balance(board, actor)
    const selected = applyUci(board, uci)
    if (!selected || board.fen() !== expectedFen) return null

    const after = balance(board, actor)
    const possibleReplies = board.moves({ verbose: true })
    const checks = possibleReplies.filter((reply) => reply.san.endsWith('+') || reply.san.endsWith('#'))
    const captures = possibleReplies.filter((reply) => Boolean(reply.captured))
    const sample = (reply: Move): ReplySample => ({
      san: reply.san,
      isCapture: Boolean(reply.captured),
      givesCheck: reply.san.endsWith('+') || reply.san.endsWith('#'),
    })

    return {
      move: selected.san,
      materialChange: after - before,
      materialBalance: after,
      givesCheck: board.isCheck(),
      isCheckmate: board.isCheckmate(),
      isStalemate: board.isStalemate(),
      legalReplyCount: possibleReplies.length,
      possibleChecks: checks.length,
      possibleCaptures: captures.length,
      checkSamples: checks.slice(0, 3).map(sample),
      captureSamples: captures.slice(0, 3).map(sample),
    }
  } catch {
    return null
  }
}

/**
 * Compare two moves on the SAME board. Both branches must match the FENs
 * already verified by Position Lab. Never generate a reply for the PV.
 */
export function buildTacticalComparison(
  played: Move | null,
  lesson: PositionLesson | null,
  verifiedVariation: VerifiedVariation | null,
): TacticalComparison | null {
  if (!played || !lesson?.alternative || lesson.warning || lesson.alternativeSameAsPlayed) return null
  const uciPlayed = `${played.from}${played.to}${played.promotion ?? ''}`
  if (uciPlayed !== lesson.played.uci) return null
  const actor = played.color
  const playedBranch = branch(played.before, uciPlayed, played.after, actor)
  const alternativeBranch = branch(
    played.before, lesson.alternative.uci, lesson.alternative.afterFen, actor,
  )
  if (!playedBranch || !alternativeBranch) return null

  // Only a replay-validated, SAVED principal variation can supply an engine reply.
  const first = verifiedVariation?.moves[0]
  const second = verifiedVariation?.moves[1]
  const savedEngineReply = verifiedVariation?.source === 'saved_principal_variation'
    && verifiedVariation.startFen === played.before
    && first?.uci === lesson.alternative.uci
    && second?.playedBy !== lesson.side
      ? second?.label ?? null
      : null

  return {
    played: playedBranch,
    alternative: alternativeBranch,
    savedEngineReply,
    caveat: 'These are immediate legal-move facts, not an engine ranking of replies or proof that a tactic works. Material totals use basic pawn-point values and exclude positional compensation.',
  }
}
