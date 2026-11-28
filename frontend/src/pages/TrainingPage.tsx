/**
 * ChessDNA AI — Step 44: interactive training with account-scoped cloud progress.
 *
 * Exercises are derived from saved PGNs and verified engine first choices.
 * Training attempts sync through authenticated FastAPI with revision checks.
 * No Chess.com proprietary game review or invented tactical line is used.
 *
 * A puzzle is offered only when its original FEN and engine recommendation
 * are consistent with the saved PGN, the move is legal, and the candidate is
 * different from the recorded inaccuracy/mistake/blunder.
 */
import { useEffect, useMemo, useState } from 'react'
import type { Session } from '@supabase/supabase-js'
import { Chess } from 'chess.js'
import type { Move, PieceSymbol, Square } from 'chess.js'
import { Link } from 'react-router'
import {
  AlertCircle, ArrowRight, BookOpen, ChevronLeft, ChevronRight,
  Eye, FlipHorizontal2, Lightbulb, LoaderCircle, RefreshCw, RotateCcw, Target,
} from 'lucide-react'
import { apiBaseUrl } from '../lib/supabase'
import { gradeOf, moveAssessment, moveCentipawnLoss, moveRecord } from '../lib/reviewInsights'
import {
  exerciseSignature, loadTrainingProgress,
} from '../lib/trainingProgress'
import type { PracticeOutcome } from '../lib/trainingProgress'
import { useTrainingCloudProgress } from '../lib/trainingCloud'

type Data = Record<string, unknown>
type Side = 'white' | 'black'
type Grade = 'inaccuracy' | 'mistake' | 'blunder'
type Promotion = { from: Square; to: Square }

type Puzzle = {
  id: string
  gameId: string
  gameTitle: string
  beforeFen: string
  side: Side
  ply: number
  playedSan: string
  bestUci: string
  bestSan: string
  grade: Grade
  lossCp: number | null
  event: string
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const UCI = /^[a-h][1-8][a-h][1-8][qrbn]?$/
const MAX_GAMES_TO_CHECK = 12
const MAX_EXERCISES = 60
const files = 'abcdefgh'
const PIECES: Record<'w' | 'b', Record<PieceSymbol, string>> = {
  w: { k: '♔', q: '♕', r: '♖', b: '♗', n: '♘', p: '♙' },
  b: { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟︎' },
}

function object(value: unknown): Data | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? value as Data : null
}
function text(value: Data | null, ...keys: string[]): string | null {
  for (const key of keys) {
    const item = value?.[key]
    if (typeof item === 'string' && item.trim()) return item.trim()
  }
  return null
}
function moveUci(move: Move): string {
  return `${move.from}${move.to}${move.promotion ?? ''}`
}
function playedSide(move: Move): Side {
  return move.color === 'w' ? 'white' : 'black'
}

/** Ignore only non-capturable en-passant representation differences. */
function samePosition(saved: string, replay: string): boolean {
  if (saved === replay) return true
  const a = saved.split(' ')
  const b = replay.split(' ')
  if (a.length !== 6 || b.length !== 6) return false
  for (const i of [0, 1, 2, 4, 5]) if (a[i] !== b[i]) return false
  try {
    const enPassantLegal = (fen: string) => new Chess(fen)
      .moves({ verbose: true }).some((move) => move.flags.includes('e'))
    return !enPassantLegal(saved) && !enPassantLegal(replay)
  } catch {
    return false
  }
}

function savedBestUci(entry: Data): string | null {
  const before = object(entry.evaluation_before) ?? object(entry.before_evaluation)
  const best = text(before, 'best_move_uci', 'best_move')
    ?? text(entry, 'best_move_uci', 'engine_best_move')
  return best && UCI.test(best) ? best : null
}

/** No unverified FEN or illegal Stockfish first move becomes a quiz. */
function puzzlesFromGame(gameId: string, pgn: string, analysis: Data): Puzzle[] {
  const payload = object(analysis.analysis_payload)
  const color = analysis.player_color
  if (!payload || (color !== 'white' && color !== 'black')) return []
  const chess = new Chess()
  chess.loadPgn(pgn)
  const history = chess.history({ verbose: true })
  const headers = chess.header()
  const title = `${headers.White || 'White'} vs ${headers.Black || 'Black'}`
  const puzzles: Puzzle[] = []

  for (let i = 0; i < history.length; i++) {
    const move = history[i]
    if (playedSide(move) !== color) continue
    const entry = moveRecord(payload, i + 1)
    if (!entry) continue
    const grade = gradeOf(moveAssessment(entry))
    if (grade !== 'inaccuracy' && grade !== 'mistake' && grade !== 'blunder') continue
    const before = text(entry, 'fen_before')
    if (!before || !samePosition(before, move.before)) continue
    const bestUci = savedBestUci(entry)
    if (!bestUci || bestUci === moveUci(move)) continue
    try {
      const position = new Chess(move.before)
      const best = position.move({
        from: bestUci.slice(0, 2) as Square,
        to: bestUci.slice(2, 4) as Square,
        ...(bestUci.length === 5 ? { promotion: bestUci[4] } : {}),
      })
      if (!best) continue
      const loss = moveCentipawnLoss(entry)
      puzzles.push({
        id: `${gameId}:${i + 1}`,
        gameId,
        gameTitle: title,
        event: headers.Event || 'Saved game',
        beforeFen: move.before,
        side: color,
        ply: i + 1,
        playedSan: move.san,
        bestUci,
        bestSan: best.san,
        grade,
        lossCp: loss,
      })
    } catch {
      // Never display an engine move that chess.js cannot legally replay.
    }
  }
  return puzzles
}

async function privateJson(session: Session, path: string, signal: AbortSignal): Promise<unknown> {
  let response: Response
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      headers: { Authorization: `Bearer ${session.access_token}` },
      signal,
    })
  } catch (error) {
    if (signal.aborted) throw error
    throw new Error('Cannot reach FastAPI. Start the backend on port 8000.')
  }
  if (response.status === 401) throw new Error('Your session has expired. Sign out and sign in again.')
  if (response.status === 404) throw new Error('Not found')
  if (!response.ok) throw new Error(`Game training data could not be loaded (HTTP ${response.status}).`)
  return response.json() as Promise<unknown>
}

async function loadTraining(session: Session, signal: AbortSignal): Promise<Puzzle[]> {
  const listing = object(await privateJson(session, '/api/v1/games?limit=20&offset=0', signal))
  const raw = listing?.games ?? listing?.items ?? listing?.results
  if (!Array.isArray(raw)) throw new Error('The game library returned an unexpected response.')
  const ids = raw
    .map((g) => object(g))
    .filter((g): g is Data => Boolean(g))
    .filter((g) => text(g, 'analysis_status') === 'completed')
    .map((g) => text(g, 'id', 'game_id'))
    .filter((id): id is string => Boolean(id && UUID.test(id)))
    .slice(0, MAX_GAMES_TO_CHECK)

  const results = await Promise.allSettled(ids.map(async (id) => {
    const [gameRaw, analysisRaw] = await Promise.all([
      privateJson(session, `/api/v1/games/${id}`, signal),
      privateJson(session, `/api/v1/analysis/games/${id}`, signal),
    ])
    const game = object(gameRaw)
    const analysis = object(analysisRaw)
    if (!game || game.id !== id || !analysis || analysis.game_id !== id || analysis.status !== 'completed') return []
    const pgn = text(game, 'pgn_text', 'normalized_pgn', 'pgn')
    return pgn ? puzzlesFromGame(id, pgn, analysis) : []
  }))
  if (signal.aborted) return []
  if (ids.length && results.every((result) => result.status === 'rejected')) {
    throw new Error('Saved reviews could not be loaded. Check your backend connection and authentication.')
  }
  const puzzles = results.flatMap((result) => result.status === 'fulfilled' ? result.value : [])
  const ordered = puzzles.sort((a, b) => {
    const severity = { blunder: 3, mistake: 2, inaccuracy: 1 }
    return severity[b.grade] - severity[a.grade] || (b.lossCp ?? 0) - (a.lossCp ?? 0) || a.ply - b.ply
  })
  return ordered.slice(0, MAX_EXERCISES)
}

function practiceHint(puzzle: Puzzle): string {
  const san = puzzle.bestSan
  if (san.includes('#')) return 'Look for a checkmating move.'
  if (san.includes('+')) return 'Consider forcing checks before quieter moves.'
  if (san.includes('x')) return 'Calculate captures and the replies they allow.'
  if (san.startsWith('O-O')) return 'Consider king safety and castling.'
  return 'Consider candidate moves, king safety, and your opponent’s threats.'
}

function TrainingBoard({
  fen, orientation, selected, targets, onSquare, disabled,
}: {
  fen: string
  orientation: Side
  selected: Square | null
  targets: Square[]
  onSquare: (square: Square) => void
  disabled: boolean
}) {
  const rows = useMemo(() => new Chess(fen).board(), [fen])
  const boardFiles = orientation === 'white' ? files : [...files].reverse().join('')
  const boardRanks = orientation === 'white' ? [8, 7, 6, 5, 4, 3, 2, 1] : [1, 2, 3, 4, 5, 6, 7, 8]
  return <div className="training-board" aria-label={`Training chessboard, ${orientation} at bottom`}>
    {boardRanks.flatMap((rank, r) => [...boardFiles].map((file, c) => {
      const sq = `${file}${rank}` as Square
      const piece = rows[8 - rank][files.indexOf(file)]
      const isLight = (files.indexOf(file) + rank) % 2 === 0
      return <button
        type="button" key={sq} className={`training-square ${isLight ? 'light' : 'dark'} ${selected === sq ? 'selected' : ''} ${targets.includes(sq) ? 'target' : ''}`}
        aria-label={`${sq}: ${piece ? `${piece.color === 'w' ? 'White' : 'Black'} ${piece.type}` : 'empty'}${targets.includes(sq) ? ', legal destination' : ''}`}
        disabled={disabled} onClick={() => onSquare(sq)}
      >
        {piece && <span className={`training-piece ${piece.color}`}>{PIECES[piece.color][piece.type]}</span>}
        {targets.includes(sq) && <span className="training-target-dot" />}
        {c === 0 && <small className="training-rank">{rank}</small>}
        {r === 7 && <small className="training-file">{file}</small>}
      </button>
    }))}
  </div>
}

const css = `
.training-page{max-width:1220px;margin:0 auto;color:#eaf0ff}
.training-hero{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap;margin-bottom:23px}
.training-hero h1{font-size:clamp(28px,4vw,42px);line-height:1.12;margin:10px 0}
.training-muted{color:#a2afd0;line-height:1.7;font-size:13px}
.training-kicker{font-size:11px;letter-spacing:.17em;color:#ae9cf9;font-weight:800}
.training-button{cursor:pointer;border:1px solid #3d4563;border-radius:11px;padding:11px 15px;color:#f0f0ff;background:#232a41;font-size:13px;font-weight:750;display:inline-flex;align-items:center;justify-content:center;gap:8px;transition:background .15s}
.training-button:hover:not(:disabled){background:#343a60}
.training-button:disabled{cursor:not-allowed;opacity:.43}
.training-primary{background:#796ae1;border-color:#796ae1;color:white}
.training-primary:hover:not(:disabled){background:#907ef4}
.training-layout{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(300px,.92fr);gap:20px;align-items:start}
.training-panel{background:#1c2030;border:1px solid #333d57;border-radius:19px;padding:22px}
.training-board{display:grid;grid-template-columns:repeat(8,1fr);border-radius:8px;overflow:hidden;border:1px solid #525b74;max-width:590px;margin:14px auto;width:100%}
.training-square{position:relative;aspect-ratio:1;background:#abb0c5;border:0;border-radius:0;padding:0;display:grid;place-items:center;cursor:pointer;min-width:0}
.training-square.dark{background:#6e789b}.training-square.light{background:#c5c7d5}
.training-square.selected{box-shadow:inset 0 0 0 5px #f5cd6d;background:#b3ac87}
.training-square.target{box-shadow:inset 0 0 0 4px rgba(36,141,93,.75)}
.training-square:disabled{cursor:default}.training-square:focus-visible{outline:4px solid #ffde78;outline-offset:-5px;z-index:2}
.training-piece{font-family:'Segoe UI Symbol','DejaVu Sans',serif;font-size:clamp(24px,4.5vw,53px);font-weight:400;line-height:1;position:relative;z-index:1;pointer-events:none}
.training-piece.w{color:#fffbea;text-shadow:1px 2px 1px #19202d,-1px -1px #19202d,2px -1px #19202d,-2px 1px #19202d}
.training-piece.b{color:#1c202c;text-shadow:1px 1px #f1e7c9,-1px -1px #f1e7c9,1px -1px #f1e7c9}
.training-target-dot{position:absolute;width:20%;height:20%;border-radius:50%;background:#315a53aa;pointer-events:none}
.training-rank,.training-file{position:absolute;font-size:10px;color:#1a2131;font-weight:800;pointer-events:none}
.training-rank{top:3px;left:4px}.training-file{right:4px;bottom:2px}
.training-bar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.training-badge{font-size:11px;font-weight:800;padding:6px 9px;border-radius:8px;background:#32344b;color:#dbc8ff;text-transform:capitalize}
.training-puzzle-details{border-top:1px solid #303a52;margin-top:15px;padding-top:17px;display:grid;gap:10px}
.training-puzzle-details strong{font-size:19px}
.training-actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:15px}
.training-feedback{border:1px solid #495575;border-radius:12px;padding:14px;margin-top:14px;font-size:13px;line-height:1.65;background:#272b40}
.training-feedback.success{border-color:#427e73;color:#b6eedc;background:#1c3437}
.training-feedback.warning{border-color:#8b7747;color:#eed8a7;background:#363026}
.training-meta{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:17px}
.training-metric{padding:14px;background:#242940;border:1px solid #373e59;border-radius:12px}
.training-metric strong{font-size:23px;display:block;margin-top:5px}
.training-metric small{color:#a1abc7;font-size:11px}
.training-queue{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin:16px 0}
.training-queue button{border:1px solid #474e67;border-radius:9px;padding:11px 2px;font-size:12px;font-weight:800;background:#282d43;color:#e4e5fe;cursor:pointer}
.training-queue button.active{background:#7568dc;color:#fff}.training-queue button.solved{border-color:#4b8c80;color:#9bdec8}
.training-empty{min-height:280px;display:grid;place-content:center;text-align:center;gap:12px}
.training-error{padding:12px 15px;border:1px solid #92546a;border-radius:10px;background:#392633;color:#ffbdc4}
.training-progress{height:9px;background:#333950;border-radius:20px;overflow:hidden;margin:13px 0 8px}.training-progress span{height:100%;display:block;background:#8b78f5;transition:width .2s}
.training-promotion{display:flex;gap:8px;flex-wrap:wrap;margin-top:11px}
.training-side-title{display:flex;gap:8px;align-items:center;font-size:18px;font-weight:800;margin:0 0 10px}
.training-history{display:grid;gap:8px;margin-top:12px}
.training-history button{width:100%;display:flex;align-items:center;justify-content:space-between;text-align:left;gap:10px;padding:11px;background:#262c42;color:#f1f2ff;border:1px solid #3d4763;border-radius:9px;cursor:pointer}
.training-history button:hover{background:#313855}
.training-history small{color:#a8b7d2;font-size:11px}
.training-storage-note{font-size:11px;color:#a6b5d2;line-height:1.6}
.training-clear{color:#e6bcbf}
.training-divider{height:1px;background:#37405a;margin:20px 0}
.training-storage-error{color:#f5be90;font-size:12px;padding:10px;border-radius:9px;background:#423229;margin-top:10px}
@media(max-width:950px){.training-layout{grid-template-columns:1fr}.training-board{max-width:560px}.training-page{padding:0 4px}}
@media(max-width:750px){.training-meta{grid-template-columns:repeat(2,1fr)}}
@media(max-width:520px){.training-panel{padding:13px}.training-metric{padding:10px}.training-metric strong{font-size:18px}.training-board{margin:12px auto}.training-piece{font-size:clamp(24px,9vw,48px)}}
`

export default function TrainingPage({ session }: { session: Session }) {
  const [puzzles, setPuzzles] = useState<Puzzle[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [refreshKey, setRefreshKey] = useState(0)
  const [active, setActive] = useState(0)
  const [selected, setSelected] = useState<Square | null>(null)
  const [promotion, setPromotion] = useState<Promotion | null>(null)
  const [attempt, setAttempt] = useState<{ uci: string; san: string; correct: boolean } | null>(null)
  const [revealed, setRevealed] = useState(false)
  const [showBestOnBoard, setShowBestOnBoard] = useState(false)
  const [hint, setHint] = useState(false)
  const [orientation, setOrientation] = useState<Side>('white')
  const {
    progress, status: cloudStatus, message: cloudMessage,
    storageFailed, record: saveAttempt, clearEverywhere, retrySync,
  } = useTrainingCloudProgress(session)

  function record(p: Puzzle, outcome: PracticeOutcome, moveSan?: string) {
    const version = exerciseSignature(p.gameId, p.ply, p.beforeFen, p.bestUci)
    saveAttempt(p.id, version, outcome, moveSan ?? null)
  }

  async function clearSavedProgress() {
    if (!window.confirm('Clear ALL ChessDNA training history for this account, including cloud and this browser? This cannot be undone.')) return
    if (await clearEverywhere()) resetPuzzle()
  }

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setError('')
    setPuzzles([])
    async function load() {
      try {
        const result = await loadTraining(session, controller.signal)
        if (!controller.signal.aborted) {
          const saved = loadTrainingProgress(session.user.id)
          const firstUnsolved = result.findIndex((p) => {
            const version = exerciseSignature(p.gameId, p.ply, p.beforeFen, p.bestUci)
            const entry = saved.exercises[p.id]
            return entry?.signature !== version || entry.matches === 0
          })
          setPuzzles(result)
          setActive(firstUnsolved >= 0 ? firstUnsolved : 0)
        }
      } catch (cause) {
        if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Training could not be loaded.')
      } finally {
        if (!controller.signal.aborted) setLoading(false)
      }
    }
    void load()
    return () => controller.abort()
  }, [session.access_token, session.user.id, refreshKey])

  const puzzle = puzzles[active] ?? null
  useEffect(() => {
    setSelected(null)
    setPromotion(null)
    setAttempt(null)
    setRevealed(false)
    setShowBestOnBoard(false)
    setHint(false)
    if (puzzle) setOrientation(puzzle.side)
  }, [puzzle?.id])

  const legal = useMemo(() => puzzle ? new Chess(puzzle.beforeFen).moves({ verbose: true }) : [], [puzzle])
  const targets = selected ? legal.filter((m) => m.from === selected).map((m) => m.to) : []
  const displayFen = useMemo(() => {
    if (!puzzle) return ''
    const uci = showBestOnBoard ? puzzle.bestUci : attempt?.uci
    if (!uci) return puzzle.beforeFen
    try {
      const board = new Chess(puzzle.beforeFen)
      board.move({ from: uci.slice(0, 2) as Square, to: uci.slice(2, 4) as Square, ...(uci.length === 5 ? { promotion: uci[4] } : {}) })
      return board.fen()
    } catch { return puzzle.beforeFen }
  }, [puzzle, attempt, showBestOnBoard])
  const graded = Boolean(attempt || revealed)
  const frozen = graded || showBestOnBoard || Boolean(promotion)
  const currentEntries = useMemo(() => puzzles.map((p) => {
    const signature = exerciseSignature(p.gameId, p.ply, p.beforeFen, p.bestUci)
    const entry = progress.exercises[p.id]
    return { id: p.id, signature, entry: entry?.signature === signature ? entry : null }
  }), [puzzles, progress])
  const solved = useMemo(() => new Set(currentEntries.filter((p) => (p.entry?.matches ?? 0) > 0).map((p) => p.id)), [currentEntries])
  const solvedCount = solved.size
  const attemptedCount = currentEntries.filter((p) => (p.entry?.attempts ?? 0) > 0).length
  const totalAttempts = currentEntries.reduce((total, p) => total + (p.entry?.attempts ?? 0), 0)
  const history = useMemo(() => {
    const known = new Map(currentEntries.map((p, i) => [p.id, { ...p, index: i }]))
    return progress.history.filter((event) => {
      const p = known.get(event.puzzleId)
      return p?.signature === event.signature
    }).slice(-5).reverse().map((event) => ({ ...event, index: known.get(event.puzzleId)!.index }))
  }, [currentEntries, progress.history])

  function enterMove(from: Square, to: Square, promoting?: string) {
    if (!puzzle || graded || cloudStatus === 'clearing') return
    try {
      const board = new Chess(puzzle.beforeFen)
      const played = board.move({ from, to, ...(promoting ? { promotion: promoting } : {}) })
      if (!played) return
      const uci = moveUci(played)
      const correct = uci === puzzle.bestUci
      setAttempt({ uci, san: played.san, correct })
      setPromotion(null)
      setSelected(null)
      record(puzzle, correct ? 'matched' : 'different', played.san)
    } catch {
      setSelected(null)
    }
  }
  function clickSquare(square: Square) {
    if (!puzzle || frozen || cloudStatus === 'clearing') return
    const position = new Chess(puzzle.beforeFen)
    const piece = position.get(square)
    const side = puzzle.side === 'white' ? 'w' : 'b'
    if (piece?.color === side) { setSelected((current) => current === square ? null : square); return }
    if (!selected) return
    const choices = legal.filter((move) => move.from === selected && move.to === square)
    if (choices.length > 1 && choices.some((move) => move.promotion)) { setPromotion({ from: selected, to: square }); return }
    if (choices.length === 1) enterMove(selected, square)
    else setSelected(null)
  }
  function resetPuzzle() {
    setSelected(null); setPromotion(null); setAttempt(null); setRevealed(false); setShowBestOnBoard(false); setHint(false)
  }

  return <div className="page-body training-page">
    <style>{css}</style>
    <header className="training-hero">
      <div>
        <span className="training-kicker"><Target size={14} style={{ verticalAlign: 'middle' }} /> TRAIN YOUR DECISIONS</span>
        <h1>Learn from your own games.</h1>
        <p className="training-muted">Real mistakes, actual PGN positions, and legally verified Stockfish moves. No invented solutions.</p>
      </div>
      <button className="training-button" type="button" onClick={() => setRefreshKey((k) => k + 1)} disabled={loading}>
        <RefreshCw size={16} /> Refresh exercises
      </button>
    </header>

    {loading && <div className="training-panel training-empty" role="status"><LoaderCircle size={30}/><h2>Loading your reviewed games…</h2><p className="training-muted">Only your authenticated game's saved evaluations are used.</p></div>}
    {!loading && error && <section className="training-panel training-empty" role="alert"><AlertCircle size={30} /><h2>Training could not load</h2><p className="training-error">{error}</p><button className="training-button" onClick={() => setRefreshKey((k) => k + 1)}>Retry</button></section>}
    {!loading && !error && !puzzle && <section className="training-panel training-empty"><BookOpen size={32}/><h2>No verified practice positions yet</h2><p className="training-muted">Import games, run a Stockfish review, and return here. An exercise requires a graded mistake and a different legal engine suggestion saved for the same position.</p><Link className="training-button training-primary" to="/games">Go to My Games <ArrowRight size={15}/></Link></section>}

    {!loading && !error && puzzle && <>
      <div className="training-meta" aria-label="Training progress">
        <div className="training-metric"><small>Available exercises</small><strong>{puzzles.length}</strong></div>
        <div className="training-metric"><small>Engine choices found</small><strong>{solvedCount}</strong></div>
        <div className="training-metric"><small>Exercises attempted</small><strong>{attemptedCount}</strong></div>
        <div className="training-metric"><small>Current exercise</small><strong>{active + 1}/{puzzles.length}</strong></div>
      </div>
      <div className="training-layout">
        <section className="training-panel">
          <div className="training-bar">
            <div><span className="training-kicker">POSITION {active + 1}</span><h2 className="training-side-title"><Target size={19}/> Find a stronger move</h2></div>
            <span className="training-badge">{puzzle.grade}</span>
          </div>
          <p className="training-muted"><strong>{puzzle.side === 'white' ? 'White' : 'Black'} to move.</strong> Select a piece and its destination. There may be other good moves; the recorded engine first choice is this exercise's reference.</p>
          <TrainingBoard fen={displayFen} orientation={orientation} selected={selected} targets={targets} onSquare={clickSquare} disabled={frozen || cloudStatus === 'clearing'}/>
          {promotion && <div className="training-feedback" role="group" aria-label="Choose promotion piece">
            <strong>Promote to:</strong>
            <div className="training-promotion">{(['q', 'r', 'b', 'n'] as const).map((p) => <button key={p} className="training-button" type="button" onClick={() => enterMove(promotion.from, promotion.to, p)}>{({ q: 'Queen', r: 'Rook', b: 'Bishop', n: 'Knight' })[p]}</button>)}</div>
            <button type="button" className="training-button" style={{ marginTop: 9 }} onClick={() => setPromotion(null)}>Cancel</button>
          </div>}
          {attempt && <div className={`training-feedback ${attempt.correct ? 'success' : 'warning'}`} role="status">
            <strong>{attempt.correct ? 'Found the saved Stockfish move!' : 'Legal move — but not Stockfish’s recorded first choice.'}</strong>
            <div>You played <strong>{attempt.san}</strong>. {attempt.correct ? 'You identified this position’s stored engine recommendation.' : 'Other legal moves can still be reasonable. Compare yours with the saved suggestion.'}</div>
          </div>}
          {(revealed || attempt) && <div className="training-feedback"><strong>Saved engine recommendation: {puzzle.bestSan}</strong><p className="training-muted">The original game played {puzzle.playedSan}. This exercise checks only the saved engine first move, not a forced tactic or all viable alternatives.</p></div>}
          <div className="training-actions">
            {!graded && <button className="training-button" type="button" onClick={() => setHint(true)}><Lightbulb size={15}/> Hint</button>}
            {!graded && <button className="training-button" type="button" disabled={cloudStatus === 'clearing'} onClick={() => { if (puzzle) { record(puzzle, 'revealed'); setRevealed(true) } }}><Eye size={15}/> Reveal engine move</button>}
            {graded && <button className="training-button" type="button" onClick={() => setShowBestOnBoard((v) => !v)}><Eye size={15}/>{showBestOnBoard ? 'Show your position' : 'Show engine move on board'}</button>}
            <button className="training-button" type="button" onClick={() => setOrientation((v) => v === 'white' ? 'black' : 'white')}><FlipHorizontal2 size={15}/> Flip</button>
            <button className="training-button" type="button" onClick={resetPuzzle}><RotateCcw size={15}/> Reset</button>
          </div>
          {hint && !graded && <p className="training-feedback">{practiceHint(puzzle)}</p>}
        </section>

        <aside className="training-panel">
          <h2 className="training-side-title"><BookOpen size={19}/> Your review queue</h2>
          <p className="training-muted">{puzzle.gameTitle} · {puzzle.event}</p>
          <div className="training-progress"><span style={{ width: `${puzzles.length ? (solvedCount / puzzles.length) * 100 : 0}%` }}/></div>
          <p className="training-muted">{solvedCount} of {puzzles.length} recorded engine recommendations found. {totalAttempts} attempts. Training progress is stored locally and synchronized through your authenticated ChessDNA API when available.</p>
          <div className="training-puzzle-details">
            <span className="training-kicker">FROM YOUR SAVED REVIEW</span>
            <div><strong>Move {Math.ceil(puzzle.ply / 2)}{puzzle.ply % 2 === 0 ? '…' : '.'}</strong><span className="training-muted"> · {puzzle.grade}{puzzle.lossCp !== null ? ` · ${Math.round(puzzle.lossCp)} CPL` : ''}</span></div>
            <p className="training-muted">The actual move and recommendation are hidden until you submit a move or reveal the answer.</p>
            <Link className="training-button" to={`/analysis?game_id=${encodeURIComponent(puzzle.gameId)}`}><BookOpen size={14}/> Open full game review <ArrowRight size={13}/></Link>
          </div>
          <div className="training-queue" role="group" aria-label="Choose practice position">
            {puzzles.slice(Math.max(0, active - 2), Math.min(puzzles.length, Math.max(5, active + 3))).map((p) => {
              const i = puzzles.indexOf(p)
              return <button type="button" key={p.id} onClick={() => setActive(i)} className={`${active === i ? 'active' : ''} ${solved.has(p.id) ? 'solved' : ''}`} aria-label={`Exercise ${i + 1}${solved.has(p.id) ? ', solved' : ''}`} aria-current={active === i ? 'step' : undefined}>{solved.has(p.id) ? '✓' : i + 1}</button>
            })}
          </div>
          <div className="training-actions" style={{ justifyContent: 'space-between' }}>
            <button className="training-button" type="button" disabled={active === 0} onClick={() => setActive((v) => v - 1)}><ChevronLeft size={15}/> Previous</button>
            <button className="training-button training-primary" type="button" disabled={active === puzzles.length - 1} onClick={() => setActive((v) => v + 1)}>Next exercise <ChevronRight size={15}/></button>
          </div>
          <div className="training-divider" />
          <div className="training-bar"><h3 className="training-side-title" style={{ fontSize: 15, margin: 0 }}>Recent practice</h3><button type="button" className="training-button training-clear" disabled={cloudStatus === 'clearing'} onClick={() => void clearSavedProgress()}>Clear account history</button></div>
          <div className="training-feedback" role="status" aria-live="polite" style={{ marginTop: 12 }}>
            <strong>Cloud sync: {cloudStatus === 'synced' ? 'Up to date' : cloudStatus === 'syncing' ? 'Saving…' : cloudStatus === 'checking' ? 'Checking…' : cloudStatus === 'clearing' ? 'Clearing…' : cloudStatus === 'conflict' ? 'Revision conflict' : 'Offline / not yet synced'}</strong>
            <p className="training-storage-note">{cloudMessage}</p>
            {(cloudStatus === 'offline' || cloudStatus === 'conflict') && <button type="button" className="training-button" onClick={retrySync}><RefreshCw size={14}/> Retry cloud sync</button>}
          </div>
          <p className="training-storage-note">Practice history is saved locally first, then synced to your account. A separate device may contribute additional recent attempts; counts are conservative when older histories have been truncated. No passwords or tokens are stored with progress.</p>
          {storageFailed && <p className="training-storage-error" role="alert">Browser storage blocked the local save. Cloud sync may still work, but offline changes can disappear after refresh.</p>}
          <div className="training-history" aria-label="Recent training activity">
            {!history.length && <p className="training-muted">No recorded attempts yet. Try an exercise to build your history.</p>}
            {history.map((item, i) => <button type="button" key={`${item.at}-${item.puzzleId}-${i}`} onClick={() => setActive(item.index)}>
              <span><strong>Position {item.index + 1}</strong><br/><small>{item.outcome === 'matched' ? 'Matched engine' : item.outcome === 'different' ? 'Different legal move' : 'Revealed solution'}{item.moveSan ? ` · ${item.moveSan}` : ''}</small></span>
              <small>{new Date(item.at).toLocaleDateString()}</small>
            </button>)}
          </div>
          <p className="training-muted" style={{ marginTop: 20 }}>Exercises are constructed from saved Stockfish first choices. They are practice prompts, not new engine calculations or proof that alternative legal moves are mistakes.</p>
        </aside>
      </div>
    </>}
  </div>
}
