/**
 * ChessDNA AI — Step 34: grounded, single-game coaching prompts.
 *
 * This file reads only an already-saved analysis. It never fabricates
 * candidate moves, evaluation scores, diagnoses, or engine conclusions.
 * Coaching advice is a suggested practice method, not a claim that the
 * named problem was the actual cause of an engine-classified mistake.
 */
import {
  gradeOf,
  moveAssessment,
  moveCentipawnLoss,
  moveRecord,
  moveScoreCp,
} from './reviewInsights'

export type PlayerColor = 'white' | 'black' | null
export type CriticalGrade = 'inaccuracy' | 'mistake' | 'blunder'

export interface ReplayMove {
  san: string
}

export interface CoachingMoment {
  ply: number
  moveLabel: string
  grade: CriticalGrade
  centipawnLoss: number | null
  bestMoveUci: string | null
  phaseLabel: string
  guidance: string
}

export interface TrainingFocus {
  title: string
  count: number
  detail: string
}

export interface CoachingPlan {
  assessedMoves: number
  criticalMoves: number
  moments: CoachingMoment[]
  focus: TrainingFocus[]
  evaluationCaution: string | null
}

type Obj = Record<string, unknown>

function record(value: unknown): Obj | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Obj : null
}

function readUci(move: Obj | null): string | null {
  if (!move) return null
  const before = record(move.before_evaluation) ?? record(move.evaluation_before)
  for (const source of [move, before]) {
    if (!source) continue
    for (const key of ['best_move_uci', 'best_move', 'engine_best_move']) {
      const candidate = source[key]
      if (typeof candidate === 'string' && /^[a-h][1-8][a-h][1-8][qrbn]?$/.test(candidate)) {
        return candidate
      }
    }
  }
  return null
}

function practicePrompt(grade: CriticalGrade): string {
  if (grade === 'blunder') {
    return 'Before reviewing the engine suggestion, check opponent checks, captures, and immediate threats. Write down two safer candidate moves.'
  }
  if (grade === 'mistake') {
    return 'Pause before this move and compare at least two candidate continuations. Calculate one reply for each, then inspect the saved engine suggestion.'
  }
  return 'Revisit the position, compare piece activity and king safety, and explain why the engine preferred its alternative, if one was recorded.'
}

/** A ply-based segment is an approximate place in this game, not a chess-phase diagnosis. */
function segment(ply: number, totalPlies: number): { key: 'early' | 'middle' | 'late'; label: string } {
  const fraction = totalPlies ? ply / totalPlies : 0
  if (fraction <= 1 / 3) return { key: 'early', label: 'Early portion' }
  if (fraction <= 2 / 3) return { key: 'middle', label: 'Middle portion' }
  return { key: 'late', label: 'Later portion' }
}

/**
 * Detect a suspicious sawtooth pattern for display-only caution. A rapid
 * sign flip is not by itself a data error: this flag intentionally requires
 * repeated large opposite-signed evaluations in adjacent positions.
 */
export function evaluationOrientationCaution(
  payload: unknown,
  totalPlies: number,
): string | null {
  const safeTotal = Number.isSafeInteger(totalPlies) ? Math.min(Math.max(totalPlies, 0), 256) : 0
  const scores: Array<number | null> = []
  for (let ply = 1; ply <= safeTotal; ply++) {
    scores.push(moveScoreCp(moveRecord(payload, ply)))
  }
  let largePairs = 0
  let flips = 0
  for (let i = 1; i < scores.length; i++) {
    const previous = scores[i - 1]
    const current = scores[i]
    if (previous === null || current === null) continue
    if (Math.abs(previous) < 250 || Math.abs(current) < 250) continue
    largePairs++
    if (Math.sign(previous) !== Math.sign(current)) flips++
  }
  if (largePairs >= 12 && flips >= 10 && flips / largePairs >= 0.7) {
    return 'The saved evaluation curve repeatedly switches between large positive and negative scores on adjacent moves. Verify that engine scores use one consistent player perspective before treating this graph as an advantage trend. The study prompts below do not infer causes from that curve.'
  }
  return null
}

/** Build a bounded plan from one player's saved classifications only. */
export function buildCoachingPlan(
  payload: unknown,
  moves: readonly ReplayMove[],
  playerColor: PlayerColor,
): CoachingPlan {
  const safeMoves = moves.slice(0, 256)
  const allMoments: CoachingMoment[] = []
  const counts = { early: 0, middle: 0, late: 0 }
  let assessedMoves = 0

  for (let i = 0; i < safeMoves.length; i++) {
    const ply = i + 1
    const movingSide: Exclude<PlayerColor, null> = ply % 2 ? 'white' : 'black'
    if (playerColor === null || movingSide !== playerColor) continue
    const reportMove = moveRecord(payload, ply)
    const grade = gradeOf(moveAssessment(reportMove))
    if (grade !== 'unscored') assessedMoves++
    if (grade !== 'blunder' && grade !== 'mistake' && grade !== 'inaccuracy') continue

    const stage = segment(ply, safeMoves.length)
    counts[stage.key]++
    const san = typeof safeMoves[i]?.san === 'string' ? safeMoves[i].san : '?'
    const moveNumber = Math.ceil(ply / 2)
    allMoments.push({
      ply,
      moveLabel: `${moveNumber}${movingSide === 'white' ? '.' : '...'} ${san}`,
      grade,
      centipawnLoss: moveCentipawnLoss(reportMove),
      bestMoveUci: readUci(record(reportMove)),
      phaseLabel: stage.label,
      guidance: practicePrompt(grade),
    })
  }

  const importance: Record<CriticalGrade, number> = {
    blunder: 3,
    mistake: 2,
    inaccuracy: 1,
  }
  const moments = [...allMoments]
    .sort((a, b) => importance[b.grade] - importance[a.grade]
      || (b.centipawnLoss ?? 0) - (a.centipawnLoss ?? 0)
      || a.ply - b.ply)
    .slice(0, 6)

  const focus: TrainingFocus[] = (
    [
      ['early', 'Earlier decisions'],
      ['middle', 'Middle portion decisions'],
      ['late', 'Later decisions'],
    ] as const
  )
    .filter(([key]) => counts[key] > 0)
    .sort((a, b) => counts[b[0]] - counts[a[0]])
    .map(([key, title]) => ({
      title,
      count: counts[key],
      detail: `${counts[key]} flagged move${counts[key] === 1 ? '' : 's'} in this portion of this game. Replay these positions and compare candidate moves. This does not establish a recurring weakness across games.`,
    }))

  return {
    assessedMoves,
    criticalMoves: allMoments.length,
    moments,
    focus,
    evaluationCaution: evaluationOrientationCaution(payload, safeMoves.length),
  }
}
