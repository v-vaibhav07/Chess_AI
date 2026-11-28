/**
 * ChessDNA AI — Step 38: Position-specific, evidence-grounded study.
 *
 * Uses the recorded PGN position and a SAVED Stockfish best move.
 * chess.js validates that both candidate moves are legal at the same position.
 * The text describes directly verifiable chess facts (checks, captures,
 * promotions, castling), not invented tactical/strategic explanations.
 *
 * No network requests, LLM calls, engine evaluations or database writes.
 */
import { Chess } from 'chess.js'
import type { Move, PieceSymbol, Square } from 'chess.js'
import { gradeOf, moveAssessment, moveCentipawnLoss } from './reviewInsights'

export type ChessColor = 'white' | 'black'
export interface MoveEvidence {
  san: string
  uci: string
  afterFen: string
  observations: string[]
}
export interface PositionLesson {
  label: string
  side: ChessColor
  grade: string | null
  lossCp: number | null
  played: MoveEvidence
  alternative: MoveEvidence | null
  alternativeSameAsPlayed: boolean
  warning: string | null
  practiceQuestions: string[]
}

type Data = Record<string, unknown>

function object(value: unknown): Data | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Data : null
}
function text(source: Data | null, ...keys: string[]): string | null {
  if (!source) return null
  for (const key of keys) {
    const value = source[key]
    if (typeof value === 'string' && value.trim()) return value.trim()
  }
  return null
}
const UCI_PATTERN = /^[a-h][1-8][a-h][1-8][qrbn]?$/

/** A candidate suggestion must be valid UCI, not a speculative SAN string. */
function savedUci(record: Data | null): string | null {
  const before = object(record?.evaluation_before) ?? object(record?.before_evaluation)
  for (const source of [before, record]) {
    const candidate = text(source, 'best_move_uci', 'best_move', 'engine_best_move')
    if (candidate && UCI_PATTERN.test(candidate)) return candidate
  }
  return null
}

const PIECE_NAME: Record<PieceSymbol, string> = {
  p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king',
}

function describe(move: Move, board: Chess): MoveEvidence {
  const observations: string[] = []
  if (move.captured) observations.push(`Captures a ${PIECE_NAME[move.captured]}.`)
  if (move.promotion) observations.push(`Promotes a pawn to a ${PIECE_NAME[move.promotion]}.`)
  if (move.san.startsWith('O-O')) observations.push('Castles the king and rook.')
  if (board.isCheckmate()) observations.push('Delivers checkmate.')
  else if (board.isCheck()) observations.push('Gives check.')
  if (!observations.length) observations.push('Does not immediately capture, promote, castle, or give check.')
  return {
    san: move.san,
    uci: `${move.from}${move.to}${move.promotion ?? ''}`,
    afterFen: board.fen(),
    observations,
  }
}

/**
 * python-chess and chess.js may serialize a non-capturable en-passant square
 * differently. Treat those FENs as equivalent ONLY when every other field
 * matches and neither position offers a legal en-passant move.
 */
function equivalentPositionFen(saved: string, replay: string): boolean {
  if (saved === replay) return true
  const a = saved.split(' ')
  const b = replay.split(' ')
  if (a.length !== 6 || b.length !== 6) return false
  for (const i of [0, 1, 2, 4, 5]) if (a[i] !== b[i]) return false
  try {
    const hasEpCapture = (fen: string) => new Chess(fen)
      .moves({ verbose: true })
      .some((move) => move.flags.includes('e'))
    return !hasEpCapture(saved) && !hasEpCapture(replay)
  } catch {
    return false
  }
}

/**
 * Compare the actual and suggested move from the exact SAME legal PGN position.
 * An invalid saved FEN or illegal stored suggestion is never presented as
 * authoritative; callers get a safe warning and no speculative variation.
 */
export function buildPositionLesson(
  played: Move | null,
  storedMove: unknown,
  reviewedSide: ChessColor | null,
  ply: number,
): PositionLesson | null {
  if (!played || !Number.isSafeInteger(ply) || ply < 1) return null
  const record = object(storedMove)
  const side: ChessColor = played.color === 'w' ? 'white' : 'black'
  const label = `${Math.ceil(ply / 2)}${side === 'white' ? '.' : '...'} ${played.san}`
  const preFen = played.before
  let original: Chess
  let actualMove: Move | null
  try {
    original = new Chess(preFen)
    actualMove = original.move({
      from: played.from as Square,
      to: played.to as Square,
      ...(played.promotion ? { promotion: played.promotion } : {}),
    })
    if (!actualMove || original.fen() !== played.after) return null
  } catch {
    return null
  }
  const moveFacts = describe(actualMove, original)
  const isReviewedSide = reviewedSide === side
  const grade = isReviewedSide ? gradeOf(moveAssessment(record)) : null
  const lossCp = isReviewedSide ? moveCentipawnLoss(record) : null
  const practiceQuestions = [
    'Before choosing a move, list the legal checks, captures, and immediate threats for both sides.',
    'Compare the consequences of the played move with the saved Stockfish alternative, one move at a time.',
    'What could the opponent play next? Calculate a reply before viewing another position.',
  ]
  let alternative: MoveEvidence | null = null
  let warning: string | null = null
  const engineUci = savedUci(record)
  const recordFen = text(record, 'fen_before')
  if (!isReviewedSide) {
    warning = reviewedSide
      ? `This move was played by ${side}; the saved classifications were calculated for ${reviewedSide}.`
      : 'The saved analysis does not identify which side was reviewed, so an engine alternative is not asserted.'
  } else if (recordFen && !equivalentPositionFen(recordFen, preFen)) {
    warning = 'The saved move position does not match the PGN position. The engine suggestion was withheld.'
  } else if (!engineUci) {
    warning = 'No legal UCI best-move suggestion was stored for this decision.'
  } else {
    try {
      const candidate = new Chess(preFen)
      const suggestedMove = candidate.move({
        from: engineUci.slice(0, 2) as Square,
        to: engineUci.slice(2, 4) as Square,
        ...(engineUci.length === 5 ? { promotion: engineUci[4] } : {}),
      })
      if (!suggestedMove) {
        warning = 'The saved engine move is illegal in this PGN position, so its preview is unavailable.'
      } else {
        alternative = describe(suggestedMove, candidate)
      }
    } catch {
      warning = 'The saved engine move could not be validated against this PGN position.'
    }
  }
  return {
    label, side, grade, lossCp,
    played: moveFacts,
    alternative,
    alternativeSameAsPlayed: alternative?.uci === moveFacts.uci,
    warning,
    practiceQuestions,
  }
}
