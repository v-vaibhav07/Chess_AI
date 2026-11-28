/**
 * ChessDNA AI — Step 39: authenticated review with verified saved PV replay.
 *
 * This component never queries Supabase tables directly. All private reads and
 * real Stockfish runs go through the owner's FastAPI endpoints.
 *
 * - chess.js replays the entire stored legal PGN (even long Chess.com games).
 * - Existing saved evaluations are displayed only if present in the API.
 * - Short games use the synchronous Stockfish route.
 * - Games up to 256 plies use the authenticated background job endpoint.
 * - Background review progress is polled; the final committed report is reloaded.
 * - No engine calculations run in the browser, and none are fabricated.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import type { Session } from '@supabase/supabase-js'
import { Chess } from 'chess.js'
import type { Move, PieceSymbol, Square } from 'chess.js'
import {
  Activity, AlertCircle, ArrowLeft, ArrowRight, BookOpen, CheckCircle2,
  ChevronFirst, ChevronLast, ChevronLeft, ChevronRight, Cpu, FlipHorizontal2,
  LoaderCircle, Play, RefreshCw, RotateCcw, ShieldCheck, Sparkles, BarChart3,
} from 'lucide-react'
import { Link, useSearchParams } from 'react-router'
import { apiBaseUrl } from '../lib/supabase'
import {
  fetchReviewJob, forgetReviewJob, recallReviewJob, rememberReviewJob,
  ReviewJobApiError, startReviewJob,
} from '../lib/analysisJobs'
import type { ReviewJob } from '../lib/analysisJobs'
import {
  adjacentIssue, buildReviewInsights, gradeOf, moveAssessment, moveCentipawnLoss,
  moveRecord, moveScoreCp,
} from '../lib/reviewInsights'
import type { ReviewInsights } from '../lib/reviewInsights'
import { buildCoachingPlan } from '../lib/coachingInsights'
import type { CoachingPlan } from '../lib/coachingInsights'
import { buildPositionLesson } from '../lib/positionCoach'
import type { PositionLesson } from '../lib/positionCoach'
import { buildVerifiedVariation, variationFen } from '../lib/variationCoach'
import type { VerifiedVariation } from '../lib/variationCoach'
import { buildTacticalComparison } from '../lib/positionTactics'
import type { TacticalComparison, TacticalBranch } from '../lib/positionTactics'

const GAME_ID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const MAX_SYNC_PLIES = 60
const MAX_EXTENDED_PLIES = 256
const PIECE_CHAR: Record<'w' | 'b', Record<PieceSymbol, string>> = {
  w: { k: '♔', q: '♕', r: '♖', b: '♗', n: '♘', p: '♙' },
  b: { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟︎' },
}

type Json = Record<string, unknown>
type Notice = { tone: 'success' | 'error' | 'info'; message: string }
type BoardSide = 'white' | 'black'
type SavedGame = Json & { id: string; pgn_text: string }
type SavedAnalysis = Json & {
  game_id: string
  status: string
  player_color: BoardSide | null
  moves_analyzed: number
  positions_evaluated: number
  analysis_payload: Json | null
}
type GameReplay = {
  moves: Move[]
  fens: string[]
  white: string
  black: string
  event: string
  result: string
  date: string
}

class ApiFailure extends Error {
  readonly statusCode: number

  constructor(statusCode: number, message: string) {
    super(message)
    this.name = 'ApiFailure'
    this.statusCode = statusCode
  }
}

function asObject(value: unknown): Json | null {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as Json : null
}
function stringAt(obj: Json | null, ...keys: string[]): string | null {
  if (!obj) return null
  for (const key of keys) {
    const value = obj[key]
    if (typeof value === 'string' && value.trim()) return value.trim()
  }
  return null
}
function numberAt(obj: Json | null, ...keys: string[]): number | null {
  if (!obj) return null
  for (const key of keys) {
    const value = obj[key]
    if (typeof value === 'number' && Number.isFinite(value)) return value
  }
  return null
}
function detailOf(error: unknown): string {
  return error instanceof Error ? error.message : 'The request could not be completed.'
}
function userFacingHttpError(status: number, payload: unknown): string {
  if (status === 401) return 'Your Supabase session expired. Please sign out and sign in again.'
  if (status === 404) return 'The requested game or saved review was not found in your account.'
  if (status === 413) return 'This game exceeds the current analysis size limit. You can still replay its moves.'
  if (status === 422) return 'Check the selected player name and the saved PGN. The backend could not validate this analysis request.'
  if (status === 503) return 'The Stockfish engine or the database is unavailable. Check the backend terminal.'
  const detail = stringAt(asObject(payload), 'detail')
  return detail && detail.length < 200 ? detail : `Server request failed (HTTP ${status}).`
}
async function authorizedJson(
  session: Session,
  path: string,
  options: RequestInit = {},
): Promise<unknown> {
  let response: Response
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      ...options,
      headers: {
        ...options.headers,
        Authorization: `Bearer ${session.access_token}`,
      },
    })
  } catch (error) {
    if (options.signal?.aborted) throw error
    throw new Error('FastAPI is unreachable. Start your Python backend on port 8000.')
  }
  const json: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new ApiFailure(response.status, userFacingHttpError(response.status, json))
  return json
}

function validatedGame(value: unknown, id: string): SavedGame {
  const game = asObject(value)
  if (!game || game.id !== id) throw new Error('The backend returned an unexpected game identifier.')
  const pgn = stringAt(game, 'pgn_text', 'normalized_pgn', 'pgn')
  if (!pgn) throw new Error('This saved game does not contain PGN text.')
  return { ...game, id, pgn_text: pgn }
}
function validatedAnalysis(value: unknown, id: string): SavedAnalysis {
  const analysis = asObject(value)
  if (!analysis || analysis.game_id !== id || analysis.status !== 'completed') {
    throw new Error('The saved analysis does not match the selected game.')
  }
  return {
    ...analysis,
    game_id: id,
    status: 'completed',
    player_color: analysis.player_color === 'white' || analysis.player_color === 'black' ? analysis.player_color : null,
    moves_analyzed: numberAt(analysis, 'moves_analyzed') ?? 0,
    positions_evaluated: numberAt(analysis, 'positions_evaluated') ?? 0,
    analysis_payload: asObject(analysis.analysis_payload),
  }
}
function toReplay(pgn: string): GameReplay {
  const game = new Chess()
  game.loadPgn(pgn)
  const moves = game.history({ verbose: true })
  const tags = game.header()
  // Verbose move FENs are generated by chess.js from the actual PGN,
  // so castling, en passant, promotions and custom starts stay correct.
  const fens = [moves[0]?.before ?? game.fen(), ...moves.map((move) => move.after)]
  return {
    moves,
    fens,
    white: tags.White || 'White',
    black: tags.Black || 'Black',
    event: tags.Event || 'Saved chess game',
    result: tags.Result || '*',
    date: tags.Date || 'Date unavailable',
  }
}
function payloadMove(analysis: SavedAnalysis | null, ply: number): Json | null {
  return moveRecord(analysis?.analysis_payload, ply)
}
function assessment(move: Json | null): string | null {
  return moveAssessment(move)
}
function scoreAfter(move: Json | null, targetPerspective: BoardSide): number | null {
  return moveScoreCp(move, targetPerspective)
}
function lossInCentipawns(move: Json | null): number | null {
  return moveCentipawnLoss(move)
}
function bestMove(move: Json | null): string | null {
  const nested = move ? asObject(move.before_evaluation) ?? asObject(move.evaluation_before) : null
  return stringAt(move, 'best_move_uci', 'best_move', 'engine_best_move')
    ?? stringAt(nested, 'best_move_uci', 'best_move')
}
function readableEngineMove(uci: string | null, beforeFen: string): string | null {
  if (!uci) return null
  if (!/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(uci)) return uci
  try {
    const game = new Chess(beforeFen)
    const suggestion = game.move({
      from: uci.slice(0, 2) as Square,
      to: uci.slice(2, 4) as Square,
      ...(uci.length === 5 ? { promotion: uci[4] } : {}),
    })
    return suggestion ? `${suggestion.san} (${uci})` : uci
  } catch {
    return uci
  }
}
function classificationClass(value: string | null): string {
  return gradeOf(value)
}
function formattedAssessment(value: string | null): string {
  return value ? value.replaceAll('_', ' ') : 'Not graded'
}
function formattedScore(value: number | null): string {
  if (value === null) return '—'
  return `${value > 0 ? '+' : ''}${(value / 100).toFixed(2)}`
}

/** A compact, accessible summary; every plotted point comes from stored analysis. */
function ReviewInsightsPanel({
  insights,
  selectedPly,
  onNavigate,
  perspective,
}: {
  insights: ReviewInsights
  selectedPly: number
  onNavigate: (ply: number) => void
  perspective: string
}) {
  const chartLeft = 35
  const chartRight = 825
  const chartTop = 19
  const chartBottom = 167
  const points = insights.points
  const scored = points.filter((point) => point.scoreCp !== null)
  const maxAbs = scored.reduce((max, point) => Math.max(max, Math.abs(point.scoreCp ?? 0)), 0)
  const scale = Math.max(150, Math.min(600, Math.ceil(maxAbs / 100) * 100))
  const isClipped = maxAbs > scale
  const chartX = (ply: number) => chartLeft + (ply - 1) / Math.max(1, insights.totalPlies - 1) * (chartRight - chartLeft)
  const chartY = (cp: number) => chartTop + (scale - Math.max(-scale, Math.min(scale, cp))) / (2 * scale) * (chartBottom - chartTop)

  const segments: string[] = []
  let currentSegment: string[] = []
  points.forEach((point) => {
    if (point.scoreCp === null) {
      if (currentSegment.length) segments.push(currentSegment.join(' '))
      currentSegment = []
    } else {
      currentSegment.push(`${chartX(point.ply)},${chartY(point.scoreCp)}`)
    }
  })
  if (currentSegment.length) segments.push(currentSegment.join(' '))

  const selected = points[selectedPly - 1]
  const hasSelectedScore = selected && selected.scoreCp !== null
  const issueMarkers = points.filter((point) => point.scoreCp !== null
    && (point.grade === 'blunder' || point.grade === 'mistake' || point.grade === 'inaccuracy'))
  const grades = [
    { label: 'Best', number: insights.best, kind: 'best' },
    { label: 'Good', number: insights.good, kind: 'good' },
    { label: 'Inaccuracy', number: insights.inaccuracies, kind: 'inaccuracy' },
    { label: 'Mistake', number: insights.mistakes, kind: 'mistake' },
    { label: 'Blunder', number: insights.blunders, kind: 'blunder' },
  ]

  return (
    <section className="review-panel review-insights" aria-label="Stockfish review insights">
      <div className="review-panel-heading review-insights-heading">
        <div>
          <h2><BarChart3 size={19} /> Review insights</h2>
          <p>Recorded Stockfish evaluations · {perspective}</p>
        </div>
        <span>{insights.evaluatedPlies}/{insights.totalPlies} move scores available</span>
      </div>
      <div className="review-insights-layout">
        <div className="review-chart-area">
          {scored.length ? <>
            <svg className="review-eval-chart" viewBox="0 0 860 190" role="img" aria-label={`Evaluation graph for ${insights.evaluatedPlies} scored moves, from ${perspective}. Positive values favor the saved analysis perspective.`}>
              <rect x="35" y="19" width="790" height="148" rx="8" fill="#101828" />
              <rect x="35" y="19" width="790" height="74" fill="rgba(99,208,167,.06)" />
              <line x1="35" y1={chartY(0)} x2="825" y2={chartY(0)} stroke="#71809f" strokeDasharray="5 6" strokeWidth="1.5" />
              <text x="30" y="25" textAnchor="end" className="review-chart-axis">+{(scale/100).toFixed(1)}</text>
              <text x="30" y={chartY(0)+4} textAnchor="end" className="review-chart-axis">0</text>
              <text x="30" y="168" textAnchor="end" className="review-chart-axis">-{(scale/100).toFixed(1)}</text>
              {segments.map((segment, index) => <polyline key={index} points={segment} fill="none" stroke="#b7abff" strokeWidth="2.8" strokeLinejoin="round" strokeLinecap="round" />)}
              {issueMarkers.map((point) => <circle key={point.ply} cx={chartX(point.ply)} cy={chartY(point.scoreCp!)} r={point.grade === 'blunder' ? 4.5 : 3.2} fill={point.grade === 'blunder' ? '#ff738d' : point.grade === 'mistake' ? '#ffba78' : '#e9d487'} stroke="#151d30" strokeWidth="1" />)}
              {hasSelectedScore && <>
                <line x1={chartX(selectedPly)} y1="19" x2={chartX(selectedPly)} y2="167" stroke="#ffffff" strokeOpacity=".26" strokeDasharray="3 4" />
                <circle cx={chartX(selectedPly)} cy={chartY(selected.scoreCp!)} r="6.2" fill="#fff" stroke="#8270f2" strokeWidth="3" />
              </>}
              <text x="35" y="185" className="review-chart-axis">Ply 1</text>
              <text x="825" y="185" textAnchor="end" className="review-chart-axis">Ply {insights.totalPlies}</text>
            </svg>
            <div className="review-chart-legend"><span><i className="review-legend-line"/> Evaluation</span><span><i className="review-legend-issue"/> Inaccuracy / mistake / blunder</span></div>
            <p className="review-tip">Perspective check: {insights.scoreAudit.note}</p>
            {insights.scoreAudit.warning && <p className="review-coaching-caution" role="status"><AlertCircle size={15} aria-hidden="true" /> {insights.scoreAudit.warning}</p>}
            {isClipped && <p className="review-tip">Chart values outside ±{(scale / 100).toFixed(1)} pawns are clipped for display, not changed in the stored review.</p>}
          </> : <div className="review-chart-empty">No numerical centipawn evaluations were recorded. Mate positions are not assigned invented scores.</div>}
          <div className="review-critical-controls">
            <button className="review-button review-button--small" disabled={!insights.issuePlies.length} onClick={() => {
              const target = adjacentIssue(insights.issuePlies, selectedPly, -1)
              if (target !== null) onNavigate(target)
            }}>← Previous issue</button>
            <span>{insights.issuePlies.length} marked decision{insights.issuePlies.length === 1 ? '' : 's'}</span>
            <button className="review-button review-button--small" disabled={!insights.issuePlies.length} onClick={() => {
              const target = adjacentIssue(insights.issuePlies, selectedPly, 1)
              if (target !== null) onNavigate(target)
            }}>Next issue →</button>
          </div>
        </div>
        <div className="review-quality">
          <div className="review-quality-kpis">
            <div><span>Best / good share</span><strong>{insights.bestGoodShare === null ? '—' : `${insights.bestGoodShare.toFixed(1)}%`}</strong><small>Of {insights.gradedMoves} classified moves</small></div>
            <div><span>Average CPL</span><strong>{insights.averageCentipawnLoss === null ? '—' : insights.averageCentipawnLoss.toFixed(1)}</strong><small>Among recorded losses</small></div>
          </div>
          <div className="review-grade-bars">
            {grades.map((grade) => <div className="review-grade-bar" key={grade.kind}>
              <span>{grade.label}</span>
              <div className="review-grade-bar-track"><div className={`review-grade-bar-fill review-grade-bar-fill--${grade.kind}`} style={{ width: insights.gradedMoves ? `${100 * grade.number / insights.gradedMoves}%` : '0%' }} /></div>
              <strong>{grade.number}</strong>
            </div>)}
          </div>
          <p className="review-tip">Summary is for the saved reviewed player's classified moves only. Best/good share is a simple count, <strong>not</strong> Chess.com's Accuracy metric.</p>
        </div>
      </div>
    </section>
  )
}

/** Study suggestions derived from recorded move grades, never invented engine claims. */
function ReviewCoachingPanel({
  plan,
  onNavigate,
  moves,
}: {
  plan: CoachingPlan
  onNavigate: (ply: number) => void
  moves: readonly Move[]
}) {
  function goToMove(ply: number) {
    onNavigate(ply)
    document.getElementById('chessdna-review-board')?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  return (
    <section className="review-panel review-coaching" aria-label="Personalized game coaching">
      <div className="review-panel-heading review-coaching-heading">
        <div>
          <h2><Sparkles size={19} /> Your study plan</h2>
          <p>Practice prompts grounded in this game's saved move classifications</p>
        </div>
        <span>{plan.criticalMoves} flagged decisions · {plan.assessedMoves} graded moves</span>
      </div>
      {plan.evaluationCaution && (
        <p className="review-coaching-caution" role="status">
          <AlertCircle size={16} aria-hidden="true" /> {plan.evaluationCaution}
        </p>
      )}
      <div className="review-coaching-guide">
        <strong>Practice loop</strong>
        <p>Choose a flagged move → replay the position before it → consider two alternatives → compare the saved Stockfish suggestion → explain what you learned.</p>
      </div>
      {plan.criticalMoves === 0 ? (
        <p className="review-muted">No mistakes, blunders, or inaccuracies were flagged for the reviewed side in this saved report. Try reviewing other games to identify consistent patterns.</p>
      ) : (
        <div className="review-coaching-layout">
          <div>
            <h3>Key moments to revisit</h3>
            <div className="review-coaching-moments">
              {plan.moments.map((item) => (
                <div className="review-coaching-moment" key={item.ply}>
                  <div className="review-coaching-moment-top">
                    <strong>{item.moveLabel}</strong>
                    <span className={`review-coaching-grade review-coaching-grade--${item.grade}`}>{item.grade}</span>
                    {item.centipawnLoss !== null && <small>{Math.round(item.centipawnLoss)} CPL</small>}
                  </div>
                  <p>{item.guidance}</p>
                  <div className="review-coaching-moment-bottom">
                    <small>{item.phaseLabel} · {item.bestMoveUci ? 'Engine alternative saved' : 'No saved alternative'}</small>
                    <button type="button" className="review-button review-button--small" onClick={() => goToMove(item.ply)} aria-label={`Review ${item.moveLabel} on the chessboard`}>Study move <ArrowRight size={13}/></button>
                  </div>
                </div>
              ))}
            </div>
          </div>
          <div className="review-coaching-focus">
            <h3>Where to focus in this game</h3>
            {plan.focus.map((item) => (
              <div key={item.title} className="review-coaching-focus-row">
                <strong>{item.title} <span>{item.count}</span></strong>
                <p>{item.detail}</p>
              </div>
            ))}
            <p className="review-tip">These are study suggestions, not automatic explanations of why a move was wrong. ChessDNA needs multiple analyzed games for recurring-weakness conclusions.</p>
          </div>
        </div>
      )}
      <span className="review-coaching-sr">{moves.length} moves available for replay.</span>
    </section>
  )
}

function signedMaterial(value: number): string {
  return `${value > 0 ? '+' : ''}${value}`
}

function BranchEvidence({ branch, label }: { branch: TacticalBranch; label: string }) {
  return <div className="review-tactics-branch">
    <div className="review-tactics-heading"><span>{label}</span><strong>{branch.move}</strong></div>
    <div className="review-tactics-facts">
      <span>Material change: <strong>{signedMaterial(branch.materialChange)}</strong> points</span>
      <span>Material balance: <strong>{signedMaterial(branch.materialBalance)}</strong> points</span>
      <span>{branch.isCheckmate ? 'Checkmate' : branch.isStalemate ? 'Stalemate' : branch.givesCheck ? 'Gives check' : 'No immediate check'}</span>
    </div>
    <div className="review-tactics-replies">
      <strong>Opponent's legal options ({branch.legalReplyCount} total)</strong>
      <p>Checking replies: {branch.possibleChecks}{branch.checkSamples.length ? ` — ${branch.checkSamples.map((r) => r.san).join(', ')}` : ''}</p>
      <p>Capturing replies: {branch.possibleCaptures}{branch.captureSamples.length ? ` — ${branch.captureSamples.map((r) => r.san).join(', ')}` : ''}</p>
    </div>
  </div>
}

function TacticalComparisonPanel({ tactics }: { tactics: TacticalComparison }) {
  return <section className="review-tactics" aria-label="Verified tactical comparison">
    <div className="review-tactics-intro">
      <strong>Immediate tactical comparison</strong>
      <p>Both moves are replayed legally from the same position. Reply counts show available moves, not Stockfish's preferred reply.</p>
    </div>
    <div className="review-tactics-grid">
      <BranchEvidence branch={tactics.played} label="Played" />
      <BranchEvidence branch={tactics.alternative} label="Stockfish suggestion" />
    </div>
    {tactics.savedEngineReply && <p className="review-tactics-saved"><CheckCircle2 size={14} /> Saved engine reply in the verified PV: <strong>{tactics.savedEngineReply}</strong></p>}
    <p className="review-tip">{tactics.caveat}</p>
  </section>
}

/**
 * The study panel is deliberately based on legal moves and saved data only.
 * "Preview" changes the board display, not the imported game or database.
 */
function PositionCoachPanel({
  lesson,
  showingAlternative,
  onToggleAlternative,
  variation,
  tactics,
  variationStep,
  onStartVariation,
  onVariationStep,
  onExitVariation,
}: {
  lesson: PositionLesson | null
  showingAlternative: boolean
  onToggleAlternative: () => void
  variation: VerifiedVariation | null
  tactics: TacticalComparison | null
  variationStep: number | null
  onStartVariation: () => void
  onVariationStep: (step: number) => void
  onExitVariation: () => void
}) {
  return (
    <div className="review-position-lab" aria-label="Position-specific coaching">
      <div className="review-position-title">
        <h3><Sparkles size={16} /> Position lab</h3>
        <span>Saved PGN + verified legal moves</span>
      </div>
      {!lesson ? (
        <p className="review-muted">Select a move to compare what was played against any saved Stockfish suggestion.</p>
      ) : <>
        <p className="review-position-heading">
          <strong>{lesson.label}</strong>
          {lesson.grade && lesson.grade !== 'unscored' && <span className={`review-coaching-grade review-coaching-grade--${lesson.grade}`}>{lesson.grade}</span>}
          {lesson.lossCp !== null && <span>{Math.round(lesson.lossCp)} CPL</span>}
        </p>
        <div className="review-position-columns">
          <div className={`review-position-choice ${!showingAlternative ? 'is-shown' : ''}`}>
            <small>Move played</small>
            <strong>{lesson.played.san}</strong>
            <ul>{lesson.played.observations.map((fact) => <li key={fact}>{fact}</li>)}</ul>
          </div>
          <div className={`review-position-choice ${showingAlternative ? 'is-shown' : ''}`}>
            <small>Recorded engine suggestion</small>
            {lesson.alternative ? <>
              <strong>{lesson.alternative.san}</strong>
              <ul>{lesson.alternative.observations.map((fact) => <li key={fact}>{fact}</li>)}</ul>
            </> : <p className="review-muted">No verified alternative to preview.</p>}
          </div>
        </div>
        {lesson.alternative && !lesson.alternativeSameAsPlayed && <button
          type="button"
          className="review-button review-button--small review-position-preview"
          onClick={onToggleAlternative}
          aria-pressed={showingAlternative}
        >{showingAlternative ? 'Return to played position' : `Preview ${lesson.alternative.san} on board`}</button>}
        {lesson.alternativeSameAsPlayed && <p className="review-tip">The saved Stockfish move matches the move played.</p>}
        {showingAlternative && <p className="review-coaching-caution" role="status"><AlertCircle size={15} /> Showing a hypothetical one-move alternative, not part of the recorded game. Use the button above to return.</p>}
        {lesson.warning && <p className="review-tip">{lesson.warning}</p>}
        {variation && <div className="review-variation" aria-label="Verified Stockfish continuation">
          <div className="review-variation-heading">
            <strong>{variation.source === 'saved_principal_variation' ? 'Saved Stockfish variation' : 'Verified single-move suggestion'}</strong>
            <span>{variation.moves.length} legal {variation.moves.length === 1 ? 'ply' : 'plies'} checked</span>
          </div>
          <p>Each move below was read from the saved analysis and replayed legally from this position. No unrecorded opponent replies are generated.</p>
          <div className="review-variation-line" role="group" aria-label="Engine line moves">
            {variation.moves.map((item, index) => <button
              type="button"
              key={`${index}-${item.uci}`}
              className={`review-variation-move ${variationStep === index + 1 ? 'is-active' : ''}`}
              onClick={() => onVariationStep(index + 1)}
              aria-pressed={variationStep === index + 1}
              title={`${item.playedBy} played ${item.san}${item.captured ? ' · capture' : ''}${item.gaveCheck ? ' · check' : ''}`}
            >{item.label}</button>)}
          </div>
          {variation.warning && <p className="review-variation-warning" role="status">{variation.warning}</p>}
          {variation.truncated && <p className="review-tip">Showing at most eight plies from the saved line.</p>}
          {variationStep === null ? <button type="button" className="review-button review-button--small" onClick={onStartVariation}>Replay saved line <ChevronRight size={14}/></button>
            : <div className="review-variation-controls">
              <button type="button" className="review-button review-button--small" onClick={() => onVariationStep(Math.max(0, variationStep - 1))} disabled={variationStep === 0}><ChevronLeft size={14}/> Previous</button>
              <span role="status">Variation ply {variationStep} / {variation.moves.length} · separate from actual game</span>
              <button type="button" className="review-button review-button--small" onClick={() => onVariationStep(Math.min(variation.moves.length, variationStep + 1))} disabled={variationStep === variation.moves.length}>Next <ChevronRight size={14}/></button>
              <button type="button" className="review-button review-button--small" onClick={onExitVariation}>Return to game</button>
            </div>}
        </div>}
        {tactics && <TacticalComparisonPanel tactics={tactics} />}
        <div className="review-position-questions">
          <strong>Practice from this position</strong>
          <ol>{lesson.practiceQuestions.map((q) => <li key={q}>{q}</li>)}</ol>
        </div>
        <p className="review-tip">Capture/check/castling notes are verified by chess.js. This panel does not claim to prove why Stockfish preferred a move or calculate further variations.</p>
      </>}
    </div>
  )
}

function AnalysisChessboard({
  fen, lastMove, orientation,
}: {
  fen: string
  lastMove: Move | null
  orientation: BoardSide
}) {
  const board = useMemo(() => new Chess(fen).board(), [fen])
  const files = orientation === 'white' ? 'abcdefgh' : 'hgfedcba'
  const ranks = orientation === 'white' ? [8, 7, 6, 5, 4, 3, 2, 1] : [1, 2, 3, 4, 5, 6, 7, 8]
  return (
    <div className="review-board" role="img" aria-label={`Chess position, ${orientation} at the bottom, FEN ${fen}`}>
      {ranks.flatMap((rank, displayRow) => [...files].map((file, displayCol) => {
        const square = `${file}${rank}` as Square
        const piece = board[8 - rank]['abcdefgh'.indexOf(file)]
        const light = ('abcdefgh'.indexOf(file) + rank) % 2 === 0
        const highlighted = lastMove?.from === square || lastMove?.to === square
        return (
          <div key={square} className={`review-square ${light ? 'review-square--light' : 'review-square--dark'} ${highlighted ? 'review-square--last' : ''}`} title={piece ? `${piece.color === 'w' ? 'White' : 'Black'} ${piece.type.toUpperCase()} · ${square}` : square}>
            {piece && <span className={`review-piece review-piece--${piece.color}`}>{PIECE_CHAR[piece.color][piece.type]}</span>}
            {displayCol === 0 && <span className="review-rank">{rank}</span>}
            {displayRow === 7 && <span className="review-file">{file}</span>}
          </div>
        )
      }))}
    </div>
  )
}

export default function AnalysisPage({ session }: { session: Session }) {
  const [params] = useSearchParams()
  const gameId = params.get('game_id')
  const validId = gameId && GAME_ID_PATTERN.test(gameId) ? gameId : null
  const [game, setGame] = useState<SavedGame | null>(null)
  const [replay, setReplay] = useState<GameReplay | null>(null)
  const [analysis, setAnalysis] = useState<SavedAnalysis | null>(null)
  const [loading, setLoading] = useState(false)
  const [running, setRunning] = useState(false)
  const [jobId, setJobId] = useState<string | null>(null)
  const [job, setJob] = useState<ReviewJob | null>(null)
  const [jobConnectionError, setJobConnectionError] = useState('')
  const [error, setError] = useState('')
  const [analysisWarning, setAnalysisWarning] = useState('')
  const [notice, setNotice] = useState<Notice | null>(null)
  const [ply, setPly] = useState(0)
  const [orientation, setOrientation] = useState<BoardSide>('white')
  const [previewAlternative, setPreviewAlternative] = useState(false)
  const [variationStep, setVariationStep] = useState<number | null>(null)
  const [playerSide, setPlayerSide] = useState<BoardSide>('white')
  const [reloadCounter, setReloadCounter] = useState(0)

  useEffect(() => {
    setGame(null)
    setReplay(null)
    setAnalysis(null)
    setError('')
    setAnalysisWarning('')
    setNotice(null)
    setJob(null)
    setJobConnectionError('')
    setJobId(validId ? recallReviewJob(session.user.id, validId) : null)
    setPly(0)
    setPlayerSide('white')
    setOrientation('white')
    setPreviewAlternative(false)
    setVariationStep(null)
    if (!validId) return

    const controller = new AbortController()
    setLoading(true)
    async function load() {
      try {
        const gameResponse = await authorizedJson(session, `/api/v1/games/${validId}`, { signal: controller.signal })
        const parsedGame = validatedGame(gameResponse, validId!)
        const parsedReplay = toReplay(parsedGame.pgn_text)
        if (controller.signal.aborted) return
        setGame(parsedGame)
        setReplay(parsedReplay)
        try {
          const savedResponse = await authorizedJson(session, `/api/v1/analysis/games/${validId}`, { signal: controller.signal })
          const stored = validatedAnalysis(savedResponse, validId!)
          if (!controller.signal.aborted) setAnalysis(stored)
        } catch (analysisError) {
          if (!controller.signal.aborted && !(analysisError instanceof ApiFailure && analysisError.statusCode === 404)) {
            setAnalysisWarning(detailOf(analysisError))
          }
        }
      } catch (loadError) {
        if (!controller.signal.aborted) setError(detailOf(loadError))
      } finally {
        if (!controller.signal.aborted) setLoading(false)
      }
    }
    void load()
    return () => controller.abort()
  }, [validId, session.access_token, session.user.id, reloadCounter])

  const maxPly = replay?.moves.length ?? 0
  const insights = useMemo(() => analysis
    ? buildReviewInsights(analysis.analysis_payload, maxPly, analysis.player_color)
    : null, [analysis, maxPly])
  const coachingPlan = useMemo(() => analysis && replay
    ? buildCoachingPlan(analysis.analysis_payload, replay.moves, analysis.player_color)
    : null, [analysis, replay])
  const perspectiveLabel = analysis?.player_color && replay
    ? `${analysis.player_color === 'white' ? replay.white : replay.black} (${analysis.player_color}) perspective`
    : 'White viewpoint (unverified if scores lack metadata)'
  const actualPly = Math.min(ply, maxPly)
  const currentMove = actualPly ? replay?.moves[actualPly - 1] ?? null : null
  const currentRecord = payloadMove(analysis, actualPly)
  const currentGrade = assessment(currentRecord)
  const currentLoss = lossInCentipawns(currentRecord)
  const currentScore = scoreAfter(currentRecord, analysis?.player_color ?? 'white')
  const currentBestMove = actualPly && replay ? readableEngineMove(bestMove(currentRecord), replay.fens[actualPly - 1]) : null
  const positionLesson = useMemo(() => buildPositionLesson(currentMove, currentRecord, analysis?.player_color ?? null, actualPly), [currentMove, currentRecord, analysis?.player_color, actualPly])
  const verifiedVariation = useMemo(() => buildVerifiedVariation(currentMove, currentRecord, positionLesson), [currentMove, currentRecord, positionLesson])
  const tacticalComparison = useMemo(
    () => buildTacticalComparison(currentMove, positionLesson, verifiedVariation),
    [currentMove, positionLesson, verifiedVariation],
  )
  const activeVariationStep = variationStep !== null && verifiedVariation && variationFen(verifiedVariation, variationStep) !== null ? variationStep : null
  const showingAlternative = activeVariationStep === null && Boolean(previewAlternative && positionLesson?.alternative && !positionLesson.alternativeSameAsPlayed)
  const boardFen = activeVariationStep !== null && verifiedVariation
    ? variationFen(verifiedVariation, activeVariationStep)!
    : showingAlternative ? positionLesson!.alternative!.afterFen : replay?.fens[actualPly] ?? ''
  const needsExtendedJob = maxPly > MAX_SYNC_PLIES || maxPly + 1 > 90
  const exceedsExtendedLimit = maxPly > MAX_EXTENDED_PLIES
  const jobActive = jobId !== null
  const playerName = replay ? (playerSide === 'white' ? replay.white : replay.black) : ''

  const navigatePly = useCallback((next: number) => {
    setPreviewAlternative(false)
    setVariationStep(null)
    setPly(Math.max(0, Math.min(maxPly, next)))
  }, [maxPly])

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null
      const tag = target?.tagName
      if (event.altKey || event.ctrlKey || event.metaKey || tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable) return
      if (event.key === 'ArrowLeft') { event.preventDefault(); navigatePly(ply - 1) }
      if (event.key === 'ArrowRight') { event.preventDefault(); navigatePly(ply + 1) }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [navigatePly, ply])

  // A job survives page refresh, as long as this one-process FastAPI worker
  // stays alive. Poll sequentially: never overlap HTTP status requests.
  useEffect(() => {
    if (!validId || !jobId) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    let active = true
    const userId = session.user.id

    async function checkStatus(): Promise<void> {
      try {
        const status = await fetchReviewJob(session, jobId!, controller.signal)
        if (!active) return
        if (status.game_id.toLowerCase() !== validId!.toLowerCase()) {
          throw new Error('The job status belongs to a different game.')
        }
        setJob(status)
        setJobConnectionError('')

        if (status.status === 'succeeded') {
          forgetReviewJob(userId, validId!, jobId!)
          try {
            const saved = await authorizedJson(session, `/api/v1/analysis/games/${validId}`, { signal: controller.signal })
            if (!active) return
            const verified = validatedAnalysis(saved, validId!)
            if (verified.moves_analyzed !== maxPly) {
              throw new Error('The stored review contains an unexpected number of analyzed moves.')
            }
            setAnalysis(verified)
            setAnalysisWarning('')
            setNotice({ tone: 'success', message: `Full Stockfish review saved. ${verified.moves_analyzed} moves analyzed and ready to inspect.` })
          } catch (error) {
            if (!active) return
            setNotice({ tone: 'error', message: `Review finished but could not load saved results: ${detailOf(error)}. Use Refresh to retry.` })
          } finally {
            if (active) setJobId(null)
          }
          return
        }

        if (status.status === 'failed') {
          forgetReviewJob(userId, validId!, jobId!)
          setJobId(null)
          setNotice({ tone: 'error', message: status.error || 'The full-game analysis could not finish.' })
          return
        }
        timer = window.setTimeout(() => void checkStatus(), 1800)
      } catch (error) {
        if (!active || controller.signal.aborted) return
        if (error instanceof ReviewJobApiError && error.statusCode === 404) {
          forgetReviewJob(userId, validId!, jobId!)
          setJobId(null)
          setJob(null)
          setNotice({ tone: 'info', message: 'The background job status is no longer available (possibly after restarting FastAPI). Refresh the saved analysis or start another review.' })
          return
        }
        setJobConnectionError(detailOf(error))
        timer = window.setTimeout(() => void checkStatus(), 4000)
      }
    }
    void checkStatus()
    return () => {
      active = false
      controller.abort()
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [jobId, validId, maxPly, session.access_token, session.user.id])

  async function runAnalysis() {
    if (!validId || !replay || running || jobActive || exceedsExtendedLimit || maxPly === 0) return
    setRunning(true)
    setNotice(null)
    setJobConnectionError('')
    try {
      if (needsExtendedJob) {
        // 202 Accepted: this confirms the job is QUEUED, not completed.
        const created = await startReviewJob(session, validId, playerName)
        rememberReviewJob(session.user.id, validId, created.job_id)
        setJob(created)
        setJobId(created.job_id)
        setNotice({ tone: 'info', message: `Background review started for ${maxPly} half-moves. Progress will update automatically.` })
      } else {
        const result = await authorizedJson(session, '/api/v1/analysis/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ game_ids: [validId], player_name: playerName }),
        })
        const outcome = asObject(result)
        if (numberAt(outcome, 'saved_game_count') !== 1) {
          throw new Error('The backend did not confirm the completed game analysis.')
        }
        const saved = await authorizedJson(session, `/api/v1/analysis/games/${validId}`)
        setAnalysis(validatedAnalysis(saved, validId))
        setAnalysisWarning('')
        setNotice({ tone: 'success', message: 'Stockfish completed and saved the review. Move evaluations are loaded from your database.' })
      }
    } catch (requestError) {
      setNotice({ tone: 'error', message: detailOf(requestError) })
    } finally {
      setRunning(false)
    }
  }

  return (
    <div className="page-body analysis-page">
      <style>{reviewCss}</style>
      <div className="review-header">
        <div>
          <span className="section-kicker"><Activity size={13} /> STOCKFISH GAME REVIEW</span>
          <h1>See the story behind every move.</h1>
          <p>Replay your imported games, inspect real engine results, and learn from the decisions that mattered.</p>
        </div>
        <Link className="review-button" to="/games"><BookOpen size={16} /> My games</Link>
      </div>

      {!validId && <section className="review-panel review-empty"><BookOpen size={35} /><h2>Select a game to review</h2><p>Open My Games and choose <strong>Select for analysis</strong> beside an imported Chess.com game.</p><Link className="review-button review-button--primary" to="/games">Choose a game <ArrowRight size={16} /></Link></section>}
      {validId && loading && <section className="review-panel review-empty" role="status"><LoaderCircle size={32} className="review-spin" /><h2>Loading saved chess game…</h2><p>Retrieving PGN and any previous Stockfish analysis from your private account.</p></section>}
      {validId && !loading && error && <div className="review-notice review-notice--error" role="alert"><AlertCircle size={17} />{error}<button className="review-button" onClick={() => setReloadCounter((n) => n + 1)}>Retry</button></div>}
      {validId && !loading && game && replay && <>
        <div className="review-match review-panel">
          <div>
            <span className="section-kicker">{replay.event}</span>
            <h2>{replay.white} <span>vs</span> {replay.black}</h2>
            <p>{replay.date} · Result: {replay.result} · {maxPly} half-moves</p>
          </div>
          <div className="review-match__status">
            <span className={analysis ? 'review-status review-status--complete' : 'review-status'}>
              {analysis ? <CheckCircle2 size={15} /> : <Cpu size={15} />}
              {analysis ? 'Stockfish review saved' : 'Not analyzed yet'}
            </span>
            <button className="review-icon-button" title="Reload saved analysis" aria-label="Refresh game and analysis" onClick={() => setReloadCounter((n) => n + 1)}><RefreshCw size={17} /></button>
          </div>
        </div>
        {analysis && insights && <ReviewInsightsPanel insights={insights} selectedPly={actualPly} onNavigate={navigatePly} perspective={perspectiveLabel} />}
        {analysis && replay && coachingPlan && <ReviewCoachingPanel plan={coachingPlan} onNavigate={navigatePly} moves={replay.moves} />}
        <div className="review-layout">
          <section id="chessdna-review-board" className="review-panel review-board-panel" aria-label="Interactive chess replay">
            <div className="review-board-top"><strong>{orientation === 'white' ? replay.black : replay.white}</strong><span>{orientation === 'white' ? 'Black' : 'White'} pieces</span></div>
            <AnalysisChessboard fen={boardFen} lastMove={showingAlternative || activeVariationStep !== null ? null : currentMove} orientation={orientation} />
            {activeVariationStep !== null && <p className="review-variation-banner" role="status">Viewing a verified hypothetical Stockfish line, not the recorded game. Select Return to game to resume the PGN replay.</p>}
            <div className="review-board-top review-board-top--bottom"><strong>{orientation === 'white' ? replay.white : replay.black}</strong><button className="review-button review-button--small" onClick={() => setOrientation((value) => value === 'white' ? 'black' : 'white')}><FlipHorizontal2 size={15} /> Flip board</button></div>
            <div className="review-controls" aria-label="Move navigation">
              <button title="Start" aria-label="Go to start" disabled={actualPly === 0} onClick={() => navigatePly(0)}><ChevronFirst size={19} /></button>
              <button title="Previous move" aria-label="Previous move" disabled={actualPly === 0} onClick={() => navigatePly(actualPly - 1)}><ChevronLeft size={19} /></button>
              <span>Move {actualPly} / {maxPly}</span>
              <button title="Next move" aria-label="Next move" disabled={actualPly === maxPly} onClick={() => navigatePly(actualPly + 1)}><ChevronRight size={19} /></button>
              <button title="End" aria-label="Go to end" disabled={actualPly === maxPly} onClick={() => navigatePly(maxPly)}><ChevronLast size={19} /></button>
            </div>
            <label className="review-timeline"><span>Opening</span><span>Final position</span><input aria-label="Go to move" type="range" min={0} max={maxPly} value={actualPly} onChange={(event) => navigatePly(Number(event.target.value))} /></label>
            <p className="review-tip">Select a move or use ← → on your keyboard to replay the game. Last move squares are highlighted.</p>
            {analysis && <PositionCoachPanel
              lesson={positionLesson}
              showingAlternative={showingAlternative}
              onToggleAlternative={() => { setVariationStep(null); setPreviewAlternative((was) => !was) }}
              variation={verifiedVariation}
              tactics={tacticalComparison}
              variationStep={activeVariationStep}
              onStartVariation={() => { setPreviewAlternative(false); setVariationStep(0) }}
              onVariationStep={(step) => { setPreviewAlternative(false); setVariationStep(step) }}
              onExitVariation={() => setVariationStep(null)}
            />}
          </section>

          <div className="review-right">
            <section className="review-panel review-moves-panel">
              <div className="review-panel-heading"><h2><Play size={17} /> Move history</h2><span>{maxPly} plies</span></div>
              <div className="review-move-list" role="group" aria-label="Move history">
                {replay.moves.length ? Array.from({ length: Math.ceil(replay.moves.length / 2) }, (_, row) => {
                  const whiteIndex = row * 2
                  const blackIndex = whiteIndex + 1
                  const whiteMove = replay.moves[whiteIndex]
                  const blackMove = replay.moves[blackIndex]
                  return <div className="review-move-row" key={row}>
                    <span>{row + 1}.</span>
                    <button className={`${actualPly === whiteIndex + 1 ? 'active' : ''} ${classificationClass(assessment(payloadMove(analysis, whiteIndex + 1)))}`} onClick={() => navigatePly(whiteIndex + 1)} aria-label={`${row + 1}. ${whiteMove.san} — ${formattedAssessment(assessment(payloadMove(analysis, whiteIndex + 1)))}`} aria-current={actualPly === whiteIndex + 1 ? 'step' : undefined}>{whiteMove.san}</button>
                    {blackMove ? <button className={`${actualPly === blackIndex + 1 ? 'active' : ''} ${classificationClass(assessment(payloadMove(analysis, blackIndex + 1)))}`} onClick={() => navigatePly(blackIndex + 1)} aria-label={`${row + 1}... ${blackMove.san} — ${formattedAssessment(assessment(payloadMove(analysis, blackIndex + 1)))}`} aria-current={actualPly === blackIndex + 1 ? 'step' : undefined}>{blackMove.san}</button> : <span className="review-move-spacer" />}
                  </div>
                }) : <p className="review-muted">This game has no moves.</p>}
              </div>
            </section>

            <section className="review-panel review-analysis-panel">
              <div className="review-panel-heading"><h2><Cpu size={18} /> Engine review</h2>{analysis && <span>{analysis.moves_analyzed} moves analyzed</span>}</div>
              {notice && <div role={notice.tone === 'error' ? 'alert' : 'status'} className={`review-notice review-notice--${notice.tone}`}>{notice.tone === 'error' ? <AlertCircle size={16} /> : <CheckCircle2 size={16} />}{notice.message}</div>}
              {analysisWarning && <div className="review-notice review-notice--error" role="alert"><AlertCircle size={16} /> Saved analysis could not be loaded: {analysisWarning}</div>}
              {analysis ? <>
                <div className="review-score-grid">
                  <div><small>Recorded evaluation (pawns)*</small><strong>{formattedScore(currentScore)}</strong></div>
                  <div><small>Centipawn loss</small><strong>{currentLoss === null ? '—' : currentLoss.toFixed(0)}</strong></div>
                </div>
                <div className="review-grade"><span>Selected move</span><strong className={`review-grade--${classificationClass(currentGrade)}`}>{actualPly === 0 ? 'Starting position' : formattedAssessment(currentGrade)}</strong></div>
                {actualPly > 0 && currentBestMove && <p className="review-best"><Sparkles size={15} /> Engine suggestion: <strong>{currentBestMove}</strong></p>}
                <p className="review-tip">* Scores with explicit White/Black perspective metadata are normalized to the reviewed player's viewpoint. Unlabeled scores remain unchanged and are flagged above; mate scores are not invented.</p>
                <div className="review-engine-stats"><span>{analysis.positions_evaluated} positions evaluated</span><span>Private PostgreSQL result</span></div>
              </> : <p className="review-muted">There is no saved Stockfish review for this game yet. Replay its moves or start a review using your local Stockfish engine.</p>}
              <label className="review-field"><span>Which player should ChessDNA analyze?</span><select value={playerSide} onChange={(event) => setPlayerSide(event.target.value as BoardSide)}><option value="white">White: {replay.white}</option><option value="black">Black: {replay.black}</option></select></label>
              {needsExtendedJob && !exceedsExtendedLimit && <div className="review-notice review-notice--info"><Cpu size={16} /><span>This {maxPly}-half-move game will run as a background Stockfish job (maximum {MAX_EXTENDED_PLIES} half-moves). You can keep replaying moves while it processes.</span></div>}
              {exceedsExtendedLimit && <div className="review-notice review-notice--error"><AlertCircle size={16} /><span>This game has {maxPly} half-moves, exceeding the current {MAX_EXTENDED_PLIES}-half-move engine budget. The entire game remains replayable.</span></div>}
              {jobActive && <div className="review-job-progress" role="status" aria-live="polite">
                <div className="review-job-heading"><strong>{job?.status === 'running' ? 'Stockfish analyzing positions' : 'Stockfish review queued'}</strong><span>{job?.progress_percent ?? 0}%</span></div>
                <progress aria-label="Stockfish game analysis progress" value={job?.progress_percent ?? 0} max={100} />
                <p>{job?.total_positions ? `${job.completed_positions} of ${job.total_positions} positions evaluated` : 'Validating game and preparing engine…'} · Results are saved only after the whole game finishes.</p>
                {jobConnectionError && <p className="review-job-connection"><AlertCircle size={13} /> {jobConnectionError} Retrying status checks automatically.</p>}
              </div>}
              <button type="button" className="review-button review-button--primary review-run" onClick={() => void runAnalysis()} disabled={running || jobActive || exceedsExtendedLimit || maxPly === 0}>
                {running || jobActive ? <LoaderCircle size={17} className="review-spin" /> : <Activity size={17} />}
                {jobActive ? 'Full-game review in progress…' : running ? 'Starting Stockfish…' : needsExtendedJob ? (analysis ? 'Reanalyze full game' : 'Run Full Stockfish Review') : analysis ? 'Reanalyze this game' : 'Run Stockfish review'}
                {!running && !jobActive && <ArrowRight size={16} />}
              </button>
              <p className="review-tip"><ShieldCheck size={13} /> Review runs on your local FastAPI backend. Keep FastAPI running until it finishes; job progress is temporary but completed analysis is saved in PostgreSQL. No Chess.com password is used.</p>
            </section>
          </div>
        </div>
        <div className="review-bottom"><button className="review-button" onClick={() => navigatePly(0)}><RotateCcw size={16} /> Restart replay</button><Link className="review-button" to="/games"><ArrowLeft size={16} /> Back to library</Link></div>
      </>}
    </div>
  )
}

const reviewCss = `
.analysis-page{--rv-bg:#161d2c;--rv-border:#303850;--rv-purple:#8477f0; color:#e9edfa}
.analysis-page .review-header{display:flex;align-items:center;justify-content:space-between;gap:20px;flex-wrap:wrap;margin-bottom:21px}
.analysis-page .review-header .section-kicker{display:inline-flex;align-items:center;gap:7px;color:#a9a1ff;font-weight:800;font-size:10px;letter-spacing:1.3px}
.analysis-page .review-header h1{font-size:clamp(25px,3vw,37px);letter-spacing:-1.3px;line-height:1.13;margin:10px 0}
.analysis-page .review-header p{font-size:12px;color:#9eabc4;line-height:1.7;margin:0;max-width:650px}
.analysis-page .review-button{font:inherit;font-size:12px;font-weight:750;text-decoration:none;cursor:pointer;display:inline-flex;gap:8px;align-items:center;justify-content:center;background:#20283d;color:#edf1ff;border:1px solid #3b4560;border-radius:10px;padding:11px 14px;min-height:39px}
.analysis-page .review-button:hover{background:#303958;border-color:#7e74e5}
.analysis-page .review-button:disabled{opacity:.45;cursor:not-allowed}
.analysis-page .review-button--primary{background:#766bed;color:white;border-color:#8477f0}
.analysis-page .review-button--primary:hover:not(:disabled){background:#8980f4}
.analysis-page .review-button--small{font-size:11px;padding:6px 10px;min-height:32px}
.analysis-page .review-panel{border:1px solid var(--rv-border);background:var(--rv-bg);border-radius:17px;padding:20px;min-width:0}
.analysis-page .review-empty{display:flex;flex-direction:column;align-items:center;text-align:center;padding:55px 20px;gap:12px;color:#aba2fb}
.analysis-page .review-empty h2{font-size:21px;color:#f2f4ff;margin:4px 0}
.analysis-page .review-empty p{font-size:12px;color:#9eabc6;max-width:460px;line-height:1.7;margin:0 0 9px}
.analysis-page .review-match{display:flex;justify-content:space-between;flex-wrap:wrap;gap:15px;align-items:center;margin-bottom:18px}
.analysis-page .review-match .section-kicker{color:#a9a2fc;letter-spacing:1px;font-size:10px;text-transform:uppercase}
.analysis-page .review-match h2{font-size:19px;letter-spacing:-.5px;margin:8px 0}
.analysis-page .review-match h2 span{font-size:13px;color:#8999b4;font-weight:500}
.analysis-page .review-match p{font-size:11px;color:#9aaac7;margin:0}
.analysis-page .review-match__status{display:flex;gap:10px;align-items:center}
.analysis-page .review-status{border:1px solid #525067;border-radius:99px;padding:8px 12px;display:flex;align-items:center;gap:7px;font-size:11px;color:#cfcbe7}
.analysis-page .review-status--complete{border-color:#467666;color:#96e2c6;background:#142f2d}
.analysis-page .review-icon-button{display:grid;place-items:center;cursor:pointer;border:1px solid #3a445d;border-radius:9px;background:#20283b;color:#bcc8dd;width:35px;height:35px}
.analysis-page .review-layout{display:grid;grid-template-columns:minmax(320px,1fr) minmax(300px,0.82fr);gap:18px;align-items:start}
.analysis-page .review-board-panel{max-width:665px;margin:0 auto;width:100%}
.analysis-page .review-board{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));width:100%;aspect-ratio:1;overflow:hidden;border-radius:5px;border:2px solid #465272}
.analysis-page .review-square{position:relative;display:grid;place-items:center;min-width:0;aspect-ratio:1;user-select:none}
.analysis-page .review-square--light{background:#c8c8d9}
.analysis-page .review-square--dark{background:#717c9f}
.analysis-page .review-square--last{box-shadow:inset 0 0 0 100px rgba(232,210,88,.3)}
.analysis-page .review-piece{font-size:clamp(24px,4.15vw,56px);line-height:1;z-index:1;font-family:'Segoe UI Symbol','DejaVu Sans',serif;pointer-events:none}
.analysis-page .review-piece--w{color:#fffdf5;text-shadow:-1px -1px 1px #272d3e,1px 1px 2px #272d3e,0 2px 3px #272d3e}
.analysis-page .review-piece--b{color:#1a1b28;text-shadow:0 1px 1px #c1c9dc}
.analysis-page .review-file,.analysis-page .review-rank{position:absolute;font-size:9px;font-weight:800;opacity:.75;color:#18213a;z-index:2}
.analysis-page .review-rank{top:3px;left:4px}.analysis-page .review-file{right:4px;bottom:2px}
.analysis-page .review-board-top{display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:12px;color:#e6ebff;margin-bottom:12px}
.analysis-page .review-board-top span{color:#8e9fbf;font-size:10px}
.analysis-page .review-board-top--bottom{margin:12px 0 0}
.analysis-page .review-controls{display:flex;align-items:center;gap:8px;margin:18px 0 8px}
.analysis-page .review-controls button{display:grid;place-items:center;cursor:pointer;min-width:39px;height:39px;border:1px solid #424c67;background:#222c42;border-radius:9px;color:#d7e1fb}
.analysis-page .review-controls button:hover:not(:disabled){background:#3e4666}
.analysis-page .review-controls button:disabled{opacity:.35;cursor:default}
.analysis-page .review-controls span{margin:auto;font-size:11px;color:#c6d0e8;font-weight:800;white-space:nowrap}
.analysis-page .review-timeline{display:grid;grid-template-columns:1fr 1fr;gap:8px;color:#889ab8;font-size:10px;margin-top:15px}
.analysis-page .review-timeline span:nth-child(2){text-align:right}
.analysis-page .review-timeline input{grid-column:1/-1;width:100%;accent-color:#897bfa;cursor:pointer}
.analysis-page .review-tip{font-size:10px;color:#8899b8;line-height:1.7;margin:12px 0 0}
.analysis-page .review-right{display:grid;gap:18px;min-width:0}
.analysis-page .review-panel-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px;flex-wrap:wrap}
.analysis-page .review-panel-heading h2{display:flex;align-items:center;gap:9px;font-size:16px;margin:0;color:#f2f4ff}
.analysis-page .review-panel-heading span{font-size:10px;color:#9babca}
.analysis-page .review-move-list{max-height:290px;overflow:auto;scrollbar-color:#575779 transparent}
.analysis-page .review-move-row{display:grid;grid-template-columns:35px 1fr 1fr;gap:8px;align-items:center;padding:4px;border-radius:6px}
.analysis-page .review-move-row:nth-child(2n){background:#1b2436}
.analysis-page .review-move-row>span:first-child{font-size:11px;color:#8f9db7;padding-left:6px}
.analysis-page .review-move-row button{text-align:left;cursor:pointer;padding:8px 10px;background:transparent;color:#dce4f8;border:1px solid transparent;border-radius:7px;font-size:12px;font-weight:750;min-height:32px}
.analysis-page .review-move-row button.active{background:#463d80;border-color:#786be5;color:#fff}
.analysis-page .review-move-row button.blunder:not(.active){color:#ff9ea9}
.analysis-page .review-move-row button.mistake:not(.active){color:#ffc280}
.analysis-page .review-move-row button.inaccuracy:not(.active){color:#f1dba1}
.analysis-page .review-move-row button.good:not(.active){color:#9ee0c6}
.analysis-page .review-move-row button:hover{background:#343953}
.analysis-page .review-muted{font-size:12px;color:#9aaac4;line-height:1.75;margin:12px 0}
.analysis-page .review-score-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:16px 0}
.analysis-page .review-score-grid div{padding:13px;background:#101a2b;border:1px solid #323c52;border-radius:11px;display:flex;flex-direction:column;gap:7px}
.analysis-page .review-score-grid small{font-size:10px;line-height:1.4;color:#91a4c5}
.analysis-page .review-score-grid strong{font-size:24px;letter-spacing:-.8px}
.analysis-page .review-grade{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11px;color:#a6b4ca;margin:13px 0}
.analysis-page .review-grade strong{font-size:11px;text-transform:capitalize;border-radius:99px;padding:6px 10px;background:#2a344a;color:#e9ecf8}
.analysis-page .review-grade .review-grade--blunder{background:#552936;color:#ffc0c4}
.analysis-page .review-grade .review-grade--mistake{background:#58402d;color:#ffd0a2}
.analysis-page .review-grade .review-grade--inaccuracy{background:#554d31;color:#fff0b4}
.analysis-page .review-grade .review-grade--good{background:#214a40;color:#a9ead3}
.analysis-page .review-best{color:#a6b7d1;display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:12px;line-height:1.6}
.analysis-page .review-best strong{color:#aeeed8}
.analysis-page .review-engine-stats{border-top:1px solid #333e55;padding-top:12px;display:flex;gap:10px;justify-content:space-between;flex-wrap:wrap;color:#8395b5;font-size:10px}
.analysis-page .review-field{display:grid;gap:8px;color:#a8b7d1;font-size:11px;margin:22px 0 10px;font-weight:800}
.analysis-page .review-field select{border-radius:9px;background:#0e1728;border:1px solid #3f4a66;color:#edf1ff;padding:10px;font-size:12px;width:100%}
.analysis-page .review-run{width:100%;margin-top:12px}
.analysis-page .review-notice{border:1px solid #3f776f;background:#17322e;color:#c2f5e4;border-radius:10px;padding:11px;margin:12px 0;display:flex;align-items:center;gap:9px;font-size:11px;line-height:1.6}
.analysis-page .review-notice--error{border-color:#794257;background:#371d2b;color:#ffc4d0}
.analysis-page .review-notice--info{border-color:#615782;background:#272541;color:#d7d2ff}
 .analysis-page .review-job-progress{margin:15px 0 5px;padding:15px;border:1px solid #6f60b8;border-radius:11px;background:#272545}
.analysis-page .review-job-heading{display:flex;align-items:center;justify-content:space-between;gap:10px;color:#eeeaff;font-size:12px;margin-bottom:11px}
.analysis-page .review-job-heading span{color:#c6b8ff;font-weight:800;font-variant-numeric:tabular-nums}
.analysis-page .review-job-progress progress{display:block;appearance:none;width:100%;height:11px;border-radius:9px;overflow:hidden;border:0;background:#12192c;accent-color:#998bf7}
.analysis-page .review-job-progress progress::-webkit-progress-bar{background:#12192c;border-radius:9px}
.analysis-page .review-job-progress progress::-webkit-progress-value{background:#998bf7;border-radius:9px;transition:width .3s}
.analysis-page .review-job-progress progress::-moz-progress-bar{background:#998bf7;border-radius:9px}
.analysis-page .review-job-progress p{font-size:11px;color:#b6bfdb;line-height:1.6;margin:10px 0 0}
.analysis-page .review-job-progress .review-job-connection{color:#ffcfab;display:flex;align-items:center;gap:6px}
.analysis-page .review-bottom{margin-top:18px;display:flex;gap:10px;flex-wrap:wrap}
.analysis-page .review-spin{animation:review-rotate 1s linear infinite}
@keyframes review-rotate{to{transform:rotate(360deg)}}
@media(max-width:1120px){.analysis-page .review-layout{grid-template-columns:1fr}.analysis-page .review-board-panel{max-width:590px}}
@media(max-width:650px){.analysis-page .review-panel{padding:13px}.analysis-page .review-board-panel{max-width:100%}.analysis-page .review-controls{gap:4px}.analysis-page .review-controls button{min-width:33px;height:36px}.analysis-page .review-piece{font-size:clamp(19px,9vw,49px)}}

.analysis-page .review-insights{margin-bottom:18px;padding:20px 22px}
.analysis-page .review-insights-heading{margin-bottom:13px}
.analysis-page .review-insights-heading p{font-size:11px;color:#9daecb;margin:5px 0 0}
.analysis-page .review-insights-layout{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(270px,.85fr);gap:18px}
.analysis-page .review-chart-area{background:#131b2b;border:1px solid #323b55;border-radius:13px;padding:11px;min-width:0}
.analysis-page .review-eval-chart{width:100%;height:auto;display:block;max-height:275px}
.analysis-page .review-chart-axis{font-size:11px;fill:#93a4c3;font-weight:600}
.analysis-page .review-chart-legend{display:flex;gap:18px;flex-wrap:wrap;color:#9eafcb;font-size:10px;margin:6px 6px 9px}
.analysis-page .review-chart-legend span{display:inline-flex;align-items:center;gap:6px}
.analysis-page .review-chart-legend i{display:inline-block;width:13px;height:4px;border-radius:4px;background:#b7abff}
.analysis-page .review-chart-legend .review-legend-issue{height:9px;width:9px;border-radius:50%;background:#ffba78}
.analysis-page .review-chart-empty{min-height:130px;display:grid;place-items:center;text-align:center;color:#9aabca;font-size:12px;line-height:1.7;padding:18px}
.analysis-page .review-critical-controls{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin:12px 2px 0}
.analysis-page .review-critical-controls>span{font-size:10px;color:#9cacc7}
.analysis-page .review-quality{background:#121b2b;border:1px solid #333c56;border-radius:13px;padding:14px;min-width:0}
.analysis-page .review-quality-kpis{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:16px}
.analysis-page .review-quality-kpis>div{display:flex;flex-direction:column;gap:4px;background:#1c253a;padding:10px;border:1px solid #36405a;border-radius:10px}
.analysis-page .review-quality-kpis span{font-size:10px;color:#9baed1}
.analysis-page .review-quality-kpis strong{font-size:24px;color:#f5f3ff;letter-spacing:-1px}
.analysis-page .review-quality-kpis small{font-size:9px;color:#8295b8}
.analysis-page .review-grade-bars{display:grid;gap:9px}
.analysis-page .review-grade-bar{display:grid;grid-template-columns:75px 1fr 24px;gap:8px;align-items:center;color:#aebbd5;font-size:10px}
.analysis-page .review-grade-bar strong{text-align:right;color:#e7edff}
.analysis-page .review-grade-bar-track{height:8px;overflow:hidden;border-radius:8px;background:#303b55}
.analysis-page .review-grade-bar-fill{height:100%;border-radius:8px;min-width:0}
.analysis-page .review-grade-bar-fill--best{background:#78dfbe}
.analysis-page .review-grade-bar-fill--good{background:#62bda8}
.analysis-page .review-grade-bar-fill--inaccuracy{background:#e8d38a}
.analysis-page .review-grade-bar-fill--mistake{background:#ffb176}
.analysis-page .review-grade-bar-fill--blunder{background:#ff7993}
.analysis-page .review-quality .review-tip{margin-top:13px}
@media(max-width:960px){.analysis-page .review-insights-layout{grid-template-columns:1fr}}
@media(max-width:650px){.analysis-page .review-insights{padding:13px}.analysis-page .review-critical-controls{justify-content:center}.analysis-page .review-quality-kpis{grid-template-columns:1fr 1fr}}

.analysis-page .review-coaching{margin-bottom:18px;padding:20px 22px}
.analysis-page .review-coaching-heading p{font-size:11px;color:#9daecb;margin:6px 0 0}
.analysis-page .review-coaching-layout{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(250px,.85fr);gap:17px;margin-top:16px}
.analysis-page .review-coaching h3{font-size:13px;margin:0 0 12px;color:#e6e5ff}
.analysis-page .review-coaching-guide{background:#23253f;border:1px solid #535082;border-radius:12px;padding:13px 15px;margin:14px 0}
.analysis-page .review-coaching-guide strong{color:#cfc6ff;font-size:12px}
.analysis-page .review-coaching-guide p{margin:6px 0 0;color:#bac5df;font-size:11px;line-height:1.65}
.analysis-page .review-coaching-caution{display:flex;align-items:flex-start;gap:9px;border:1px solid #ad8050;background:#382e25;border-radius:12px;padding:13px;color:#ffe0b1;font-size:11px;line-height:1.7}
.analysis-page .review-coaching-caution svg{flex-shrink:0;margin-top:2px}
.analysis-page .review-coaching-moments{display:grid;gap:10px}
.analysis-page .review-coaching-moment{background:#121c2e;border:1px solid #323e56;border-radius:12px;padding:13px}
.analysis-page .review-coaching-moment-top{display:flex;align-items:center;flex-wrap:wrap;gap:9px}
.analysis-page .review-coaching-moment-top>strong{color:#f1eeff;font-size:13px}
.analysis-page .review-coaching-moment-top>small{color:#b1bcd0;font-size:10px;margin-left:auto}
.analysis-page .review-coaching-moment p{font-size:11px;line-height:1.7;color:#adbcd7;margin:9px 0}
.analysis-page .review-coaching-moment-bottom{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.analysis-page .review-coaching-moment-bottom small{color:#9cadd1;font-size:10px}
.analysis-page .review-coaching-grade{text-transform:capitalize;padding:3px 8px;border-radius:99px;font-size:10px;font-weight:800}
.analysis-page .review-coaching-grade--blunder{background:#5b2c3b;color:#ffc0d0}
.analysis-page .review-coaching-grade--mistake{background:#59432e;color:#ffd09f}
.analysis-page .review-coaching-grade--inaccuracy{background:#554e32;color:#ffefae}
.analysis-page .review-coaching-focus{background:#151f33;border:1px solid #313e58;padding:15px;border-radius:13px;align-self:start}
.analysis-page .review-coaching-focus-row{border-bottom:1px solid #303d54;padding:11px 0}
.analysis-page .review-coaching-focus-row strong{font-size:11px;display:flex;justify-content:space-between;color:#ece7ff}
.analysis-page .review-coaching-focus-row strong span{color:#c0b4fc}
.analysis-page .review-coaching-focus-row p{color:#a3b4cf;font-size:10px;line-height:1.7;margin:6px 0}
.analysis-page .review-coaching-focus .review-tip{margin-top:12px}
.analysis-page .review-coaching-sr{position:absolute;width:1px;height:1px;clip-path:inset(50%);overflow:hidden;white-space:nowrap}
@media(max-width:960px){.analysis-page .review-coaching-layout{grid-template-columns:1fr}}
@media(max-width:650px){.analysis-page .review-coaching{padding:13px}}

.analysis-page .review-position-lab{margin-top:18px;border:1px solid #50517e;border-radius:13px;padding:16px;background:#1b2440}
.analysis-page .review-position-title{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
.analysis-page .review-position-title h3{display:flex;align-items:center;gap:8px;font-size:14px;margin:0;color:#ece8ff}
.analysis-page .review-position-title>span{font-size:10px;color:#a2acd1}
.analysis-page .review-position-heading{display:flex;align-items:center;flex-wrap:wrap;gap:9px;margin:15px 0 10px;color:#dce5ff;font-size:11px}
.analysis-page .review-position-heading>strong{font-size:15px}
.analysis-page .review-position-columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.analysis-page .review-position-choice{padding:11px;border:1px solid #394766;background:#131d31;border-radius:10px;min-width:0}
.analysis-page .review-position-choice.is-shown{border-color:#9886ee;background:#282447}
.analysis-page .review-position-choice small{font-size:10px;color:#a8b7db;display:block;margin-bottom:6px}
.analysis-page .review-position-choice>strong{font-size:19px;color:#f2eaff}
.analysis-page .review-position-choice ul{padding-left:16px;margin:9px 0 0;font-size:10px;color:#b4c3e0;line-height:1.65}
.analysis-page .review-position-preview{margin-top:12px;width:100%}
.analysis-page .review-position-questions{margin-top:14px;padding-top:12px;border-top:1px solid #414760}
.analysis-page .review-position-questions strong{font-size:11px;color:#c9c0ff}
.analysis-page .review-position-questions ol{padding-left:19px;margin:8px 0 0;color:#b1c0df;font-size:10px;line-height:1.75}
@media(max-width:540px){.analysis-page .review-position-columns{grid-template-columns:1fr}}
.analysis-page .review-variation{background:#151e32;border:1px solid #4a5277;border-radius:12px;margin-top:14px;padding:13px}
.analysis-page .review-variation-heading{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.analysis-page .review-variation-heading strong{color:#e9e5ff;font-size:12px}
.analysis-page .review-variation-heading span{font-size:10px;color:#a8b7d4}
.analysis-page .review-variation p{font-size:11px;color:#bac4dc;line-height:1.65;margin:10px 0}
.analysis-page .review-variation-line{display:flex;flex-wrap:wrap;gap:7px;margin:12px 0}
.analysis-page .review-variation-move{cursor:pointer;background:#252f49;color:#ecedff;border:1px solid #4b5779;border-radius:8px;padding:7px 10px;font:inherit;font-size:11px;font-weight:700}
.analysis-page .review-variation-move:hover,.analysis-page .review-variation-move.is-active{background:#6357ac;border-color:#b6a7ff}
.analysis-page .review-variation-controls{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:13px}
.analysis-page .review-variation-controls span{font-size:10px;color:#b1bee0;flex:1;min-width:120px;text-align:center}
.analysis-page .review-variation .review-variation-warning{color:#ffcc94;background:#3a302d;border:1px solid #8b6950;border-radius:9px;padding:9px}
.analysis-page .review-tactics{margin:16px 0;background:#141e32;border:1px solid #46527b;border-radius:12px;padding:13px}
.analysis-page .review-tactics-intro strong{font-size:12px;color:#e9e6ff}
.analysis-page .review-tactics-intro p{font-size:10px;color:#abb8d7;line-height:1.7;margin:6px 0 12px}
.analysis-page .review-tactics-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.analysis-page .review-tactics-branch{background:#1d2941;border:1px solid #3e4c69;padding:11px;border-radius:10px;min-width:0}
.analysis-page .review-tactics-heading{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11px;color:#bdc9ec}
.analysis-page .review-tactics-heading strong{font-size:14px;color:#efeaff}
.analysis-page .review-tactics-facts{display:flex;flex-direction:column;gap:6px;margin-top:11px;font-size:10px;color:#becbe4}
.analysis-page .review-tactics-facts strong{color:#fff}
.analysis-page .review-tactics-replies{margin-top:12px;border-top:1px solid #475473;padding-top:9px}
.analysis-page .review-tactics-replies strong{font-size:10px;color:#d8d2ff}
.analysis-page .review-tactics-replies p{margin:6px 0;color:#b7c8e4;font-size:10px;line-height:1.5}
.analysis-page .review-tactics-saved{display:flex;align-items:center;gap:8px;color:#a1e9cc;font-size:10px;line-height:1.5}
.analysis-page .review-tactics>.review-tip{line-height:1.6;margin-top:10px}
@media(max-width:600px){.analysis-page .review-tactics-grid{grid-template-columns:1fr}}
.analysis-page .review-variation-banner{border:1px solid #7869bd;background:#262343;border-radius:10px;padding:10px;color:#dcd6ff;font-size:11px;line-height:1.6;margin:10px 0}
`
