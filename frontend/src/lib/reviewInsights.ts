/**
 * ChessDNA AI — Step 33: read-only review insights.
 *
 * All numbers here come from a previously stored Stockfish analysis.
 * Step 35 normalizes scores only when each saved evaluation supplies
 * explicit White/Black perspective metadata. Unknown scores are not flipped.
 * No additional engine analysis or Chess.com proprietary accuracy estimate
 * is computed in the browser.
 */

export type AnalyzedSide = 'white' | 'black' | null
export type Grade = 'best' | 'good' | 'inaccuracy' | 'mistake' | 'blunder' | 'unscored'

type RecordValue = Record<string, unknown>

export interface EvaluationPerspectiveAudit {
  recordedScores: number
  explicitPerspectives: number
  normalizedScores: number
  targetPerspective: 'white' | 'black'
  status: 'explicit' | 'mixed' | 'unverified' | 'empty'
  note: string
  warning: string | null
}

export interface EvaluationPoint {
  ply: number
  scoreCp: number | null
  grade: Grade
}

export interface ReviewInsights {
  evaluatedPlies: number
  totalPlies: number
  analyzedSide: AnalyzedSide
  gradedMoves: number
  best: number
  good: number
  inaccuracies: number
  mistakes: number
  blunders: number
  bestGoodShare: number | null
  averageCentipawnLoss: number | null
  issuePlies: number[]
  points: EvaluationPoint[]
  scoreAudit: EvaluationPerspectiveAudit
}

function record(value: unknown): RecordValue | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as RecordValue
    : null
}

function text(obj: RecordValue | null, keys: string[]): string | null {
  if (!obj) return null
  for (const key of keys) {
    const value = obj[key]
    if (typeof value === 'string' && value.trim()) return value.trim()
  }
  return null
}

function finiteNumber(obj: RecordValue | null, keys: string[]): number | null {
  if (!obj) return null
  for (const key of keys) {
    const value = obj[key]
    if (typeof value === 'number' && Number.isFinite(value)) return value
  }
  return null
}

export function moveRecord(payload: unknown, ply: number): RecordValue | null {
  const analysis = record(payload)
  const entries = analysis?.moves
  if (!Number.isSafeInteger(ply) || ply < 1 || !Array.isArray(entries)) return null
  return record(entries[ply - 1])
}

export function moveAssessment(move: RecordValue | null): string | null {
  if (!move) return null
  const nested = record(move.mistake) ?? record(move.move_analysis)
  return text(move, ['classification', 'category', 'move_classification', 'label'])
    ?? text(nested, ['classification', 'category', 'label'])
}

type ScoreSide = 'white' | 'black'

interface RecordedScore {
  value: number
  perspective: ScoreSide | null
}

function sideOf(value: unknown): ScoreSide | null {
  if (typeof value !== 'string') return null
  const normalized = value.trim().toLowerCase()
  if (normalized === 'white' || normalized === 'w') return 'white'
  if (normalized === 'black' || normalized === 'b') return 'black'
  return null
}

function explicitSide(source: RecordValue | null, keys: readonly string[]): ScoreSide | null {
  if (!source) return null
  for (const key of keys) {
    const value = sideOf(source[key])
    if (value) return value
  }
  return null
}

/**
 * Return the numerical score and its EXPLICIT source perspective. Never
 * infer perspective from move parity or from the player's selected color.
 * A score without metadata might already be White-relative, Black-relative,
 * player-relative or side-to-move-relative; silently flipping it is unsafe.
 */
function recordedScore(move: RecordValue | null): RecordedScore | null {
  if (!move) return null
  const nested = record(move.evaluation_after)
    ?? record(move.after_evaluation)
    ?? record(move.position_after)
    ?? record(move.after)
  const direct = finiteNumber(move, ['evaluation_after_cp', 'eval_after_cp', 'score_after_cp'])
  if (direct !== null) {
    return {
      value: direct,
      perspective: explicitSide(move, [
        'evaluation_after_perspective', 'score_after_perspective',
        'evaluation_perspective', 'score_perspective',
      ]) ?? explicitSide(nested, ['perspective', 'score_perspective', 'pov']),
    }
  }
  const nestedValue = finiteNumber(nested, ['centipawns', 'score_cp', 'cp'])
  if (nestedValue === null) return null
  return {
    value: nestedValue,
    perspective: explicitSide(nested, ['perspective', 'score_perspective', 'pov'])
      ?? explicitSide(move, ['evaluation_after_perspective', 'score_after_perspective']),
  }
}

/** Normalize only a score whose source White/Black perspective is known. */
export function moveScoreCp(
  move: RecordValue | null,
  targetPerspective: ScoreSide = 'white',
): number | null {
  const score = recordedScore(move)
  if (!score) return null
  return score.perspective && score.perspective !== targetPerspective
    ? -score.value
    : score.value
}

function alternatingLargeScores(scores: readonly (number | null)[]): boolean {
  let adjacent = 0
  let flips = 0
  for (let i = 1; i < scores.length; i++) {
    const prev = scores[i - 1]
    const curr = scores[i]
    if (prev === null || curr === null || Math.abs(prev) < 250 || Math.abs(curr) < 250) continue
    adjacent++
    if (Math.sign(prev) !== Math.sign(curr)) flips++
  }
  return adjacent >= 12 && flips >= 10 && flips / adjacent >= 0.7
}

/**
 * Reports what was actually normalized; does not claim a numerical trend
 * is correct when source perspective metadata is missing or contradictory.
 */
export function auditEvaluationPerspective(
  payload: unknown,
  totalPlies: number,
  targetPerspective: ScoreSide = 'white',
): EvaluationPerspectiveAudit {
  const safeTotal = Number.isSafeInteger(totalPlies) && totalPlies >= 0
    ? Math.min(totalPlies, 256) : 0
  let recordedScores = 0
  let explicitPerspectives = 0
  let normalizedScores = 0
  const raw: (number | null)[] = []
  const normalized: (number | null)[] = []
  for (let ply = 1; ply <= safeTotal; ply++) {
    const score = recordedScore(moveRecord(payload, ply))
    raw.push(score?.value ?? null)
    if (!score) { normalized.push(null); continue }
    recordedScores++
    if (score.perspective) explicitPerspectives++
    if (score.perspective && score.perspective !== targetPerspective) normalizedScores++
    normalized.push(moveScoreCp(moveRecord(payload, ply), targetPerspective))
  }
  const status: EvaluationPerspectiveAudit['status'] = recordedScores === 0
    ? 'empty'
    : explicitPerspectives === recordedScores ? 'explicit'
    : explicitPerspectives === 0 ? 'unverified' : 'mixed'
  let note = 'No centipawn scores are available for perspective verification.'
  let warning: string | null = null
  if (status === 'explicit') {
    note = `${recordedScores} scores have explicit perspective labels; ${normalizedScores} were sign-adjusted to ${targetPerspective}.`
    if (alternatingLargeScores(normalized)) {
      warning = 'Large alternating scores remain even after explicit perspective normalization. Review the backend score calculation before interpreting the evaluation trend.'
    }
  } else if (status === 'mixed') {
    note = `Only ${explicitPerspectives} of ${recordedScores} recorded scores identify their perspective; ${normalizedScores} were sign-adjusted.`
    warning = 'Some saved scores lack a perspective label. Unlabeled values are shown unchanged, so the graph may combine incompatible viewpoints.'
  } else if (status === 'unverified') {
    note = 'Saved scores lack explicit White/Black perspective metadata; values are shown unchanged.'
    warning = alternatingLargeScores(raw)
      ? 'The recorded evaluation switches between large positive and negative values repeatedly. Score orientation cannot be verified from the saved data; do not treat this curve as a reliable advantage trend.'
      : 'The saved score perspective cannot be verified. Check the backend score metadata before drawing conclusions from this graph.'
  }
  return { recordedScores, explicitPerspectives, normalizedScores, targetPerspective, status, note, warning }
}

export function moveCentipawnLoss(move: RecordValue | null): number | null {
  const nested = move ? record(move.mistake) ?? record(move.move_analysis) : null
  const value = finiteNumber(move, ['centipawn_loss', 'cp_loss', 'cpl'])
    ?? finiteNumber(nested, ['centipawn_loss', 'cp_loss', 'cpl'])
  return value !== null && value >= 0 ? value : null
}

export function gradeOf(value: string | null): Grade {
  if (!value) return 'unscored'
  const normalized = value.toLowerCase().replaceAll('_', ' ')
  if (normalized.includes('blunder')) return 'blunder'
  if (normalized.includes('mistake')) return 'mistake'
  if (normalized.includes('inaccuracy')) return 'inaccuracy'
  if (normalized.includes('best') || normalized.includes('excellent')) return 'best'
  if (normalized.includes('good')) return 'good'
  return 'unscored'
}

export function buildReviewInsights(
  payload: unknown,
  totalPlies: number,
  analyzedSide: AnalyzedSide,
): ReviewInsights {
  const safeTotal = Number.isSafeInteger(totalPlies) && totalPlies >= 0
    ? Math.min(totalPlies, 256)
    : 0
  const insights: ReviewInsights = {
    evaluatedPlies: 0,
    totalPlies: safeTotal,
    analyzedSide,
    gradedMoves: 0,
    best: 0,
    good: 0,
    inaccuracies: 0,
    mistakes: 0,
    blunders: 0,
    bestGoodShare: null,
    averageCentipawnLoss: null,
    issuePlies: [],
    points: [],
    scoreAudit: auditEvaluationPerspective(payload, safeTotal, analyzedSide ?? 'white'),
  }

  let cplCount = 0
  let cplSum = 0
  for (let ply = 1; ply <= safeTotal; ply++) {
    const current = moveRecord(payload, ply)
    const grade = gradeOf(moveAssessment(current))
    const scoreCp = moveScoreCp(current, analyzedSide ?? 'white')
    insights.points.push({ ply, grade, scoreCp })
    if (scoreCp !== null) insights.evaluatedPlies++

    // Only summarize the side this saved report actually assessed.
    // The first PGN ply is White's move; the second is Black's move.
    const movingSide: Exclude<AnalyzedSide, null> = ply % 2 === 1 ? 'white' : 'black'
    if (analyzedSide === null || movingSide !== analyzedSide) continue

    if (grade !== 'unscored') {
      insights.gradedMoves++
      if (grade === 'best') insights.best++
      if (grade === 'good') insights.good++
      if (grade === 'inaccuracy') insights.inaccuracies++
      if (grade === 'mistake') insights.mistakes++
      if (grade === 'blunder') insights.blunders++
      if (grade === 'inaccuracy' || grade === 'mistake' || grade === 'blunder') {
        insights.issuePlies.push(ply)
      }
    }
    const cpl = moveCentipawnLoss(current)
    if (cpl !== null) {
      cplSum += cpl
      cplCount++
    }
  }

  if (insights.gradedMoves > 0) {
    insights.bestGoodShare = 100 * (insights.best + insights.good) / insights.gradedMoves
  }
  if (cplCount > 0) {
    insights.averageCentipawnLoss = cplSum / cplCount
  }
  return insights
}

export function adjacentIssue(
  issuePlies: readonly number[],
  currentPly: number,
  direction: -1 | 1,
): number | null {
  if (!issuePlies.length) return null
  if (direction === 1) return issuePlies.find((ply) => ply > currentPly) ?? issuePlies[0]
  for (let i = issuePlies.length - 1; i >= 0; i--) {
    if (issuePlies[i] < currentPly) return issuePlies[i]
  }
  return issuePlies[issuePlies.length - 1]
}
