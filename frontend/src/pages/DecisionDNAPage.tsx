/**
 * ChessDNA AI — Step 45: honest, owner-scoped Decision DNA dashboard.
 *
 * - Reads existing saved analyses and latest persisted fingerprint via FastAPI.
 * - Grades across saved single-game reviews are DESCRIPTIVE, not clustering.
 * - The fingerprint endpoint is the latest analysis BATCH for a player; a
 *   one-game snapshot must never be portrayed as a recurring weakness.
 * - No new analysis jobs or database writes are performed from this screen.
 */
import { useEffect, useMemo, useState } from 'react'
import type { ChangeEvent, FormEvent } from 'react'
import type { Session } from '@supabase/supabase-js'
import { Link } from 'react-router'
import { Activity, AlertCircle, ArrowRight, BookOpen, BrainCircuit, CheckCircle2,
  Fingerprint, LoaderCircle, RefreshCw, ShieldCheck, Target } from 'lucide-react'
import { apiBaseUrl } from '../lib/supabase'
import { gradeOf, moveAssessment, moveCentipawnLoss } from '../lib/reviewInsights'

type Data = Record<string, unknown>
type Side = 'white' | 'black'
type Grade = 'best' | 'good' | 'inaccuracy' | 'mistake' | 'blunder'
type Counts = Record<Grade, number>
type ReviewedGame = {
  id: string
  title: string
  playerName: string
  playerSide: Side
  plies: number
  graded: number
  counts: Counts
  lossTotal: number
  lossSamples: number
}
type FingerprintSnapshot = {
  player: string
  analyzedGames: number
  opportunities: number
  mistakeCount: number
  status: string
  patterns: Data[]
}

type LoadState = 'loading' | 'ready' | 'error'
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const MAX_LIBRARY_PAGES = 2
const PAGE_SIZE = 20
const MAX_REVIEWS = 12
const BATCH_SIZE = 4
const grades: Grade[] = ['best', 'good', 'inaccuracy', 'mistake', 'blunder']
const colorFor: Record<Grade, string> = {
  best: '#7dcbb3', good: '#96c5af', inaccuracy: '#e5d38b',
  mistake: '#f5af79', blunder: '#e98f9e',
}

function obj(value: unknown): Data | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Data : null
}
function str(value: Data | null, ...keys: string[]): string | null {
  for (const key of keys) {
    const candidate = value?.[key]
    if (typeof candidate === 'string' && candidate.trim()) return candidate.trim()
  }
  return null
}
function count(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
    ? value : null
}
function samePlayer(a: string, b: string): boolean {
  return a.trim().toLowerCase() === b.trim().toLowerCase()
}
function zeroCounts(): Counts {
  return { best: 0, good: 0, inaccuracy: 0, mistake: 0, blunder: 0 }
}
function playerNames(game: Data): { white: string | null; black: string | null } {
  const headers = obj(game.pgn_headers) ?? obj(game.headers) ?? obj(game.metadata)
  return {
    white: str(game, 'white_player', 'white_name', 'white') ?? str(headers, 'White', 'white'),
    black: str(game, 'black_player', 'black_name', 'black') ?? str(headers, 'Black', 'black'),
  }
}
function labelOf(white: string | null, black: string | null): string {
  return `${white ?? 'White'} vs ${black ?? 'Black'}`
}
function moverOf(move: Data): Side | null {
  const before = str(move, 'fen_before')
  if (before) {
    const turn = before.split(' ')[1]
    if (turn === 'w') return 'white'
    if (turn === 'b') return 'black'
  }
  const mover = str(move, 'mover', 'player_color')?.toLowerCase()
  return mover === 'white' || mover === 'w' ? 'white'
    : mover === 'black' || mover === 'b' ? 'black' : null
}

async function privateJson(session: Session, path: string, signal: AbortSignal): Promise<unknown | null> {
  let response: Response
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      cache: 'no-store', signal,
      headers: { Authorization: `Bearer ${session.access_token}` },
    })
  } catch (error) {
    if (signal.aborted) throw error
    throw new Error('Cannot reach your ChessDNA backend on port 8000.')
  }
  if (response.status === 404) return null
  if (response.status === 401) throw new Error('Login expired. Sign out and sign in again.')
  if (!response.ok) throw new Error(`Unable to retrieve your saved analysis (HTTP ${response.status}).`)
  return response.json() as Promise<unknown>
}

function parseReview(game: Data, response: unknown): ReviewedGame | null {
  const id = str(game, 'id', 'game_id')
  const analysis = obj(response)
  if (!id || !UUID.test(id) || !analysis || analysis.game_id !== id || analysis.status !== 'completed') return null
  const side = analysis.player_color
  if (side !== 'white' && side !== 'black') return null
  const { white, black } = playerNames(game)
  const playerName = side === 'white' ? white : black
  if (!playerName) return null // Do not attribute grades to an unidentified player.
  const payload = obj(analysis.analysis_payload)
  const moves = payload?.moves
  if (!Array.isArray(moves)) return null
  const tally = zeroCounts()
  let graded = 0
  let lossTotal = 0
  let lossSamples = 0
  for (const rawMove of moves) {
    const move = obj(rawMove)
    if (!move || moverOf(move) !== side) continue
    const grade = gradeOf(moveAssessment(move))
    if (grade !== 'unscored') {
      tally[grade]++
      graded++
    }
    const loss = moveCentipawnLoss(move)
    if (loss !== null) { lossTotal += loss; lossSamples++ }
  }
  return {
    id, title: labelOf(white, black), playerName, playerSide: side,
    plies: count(analysis.moves_analyzed) ?? moves.length,
    graded, counts: tally, lossTotal, lossSamples,
  }
}

function parseFingerprint(value: unknown): FingerprintSnapshot | null {
  const data = obj(value)
  if (!data) return null
  const payload = obj(data.fingerprint_payload)
  const result = obj(payload?.decision_fingerprint)
  if (!result) return null
  const status = str(result, 'status') ?? 'unverified'
  return {
    player: str(data, 'player_name') ?? '',
    analyzedGames: count(data.analyzed_games) ?? 0,
    opportunities: count(data.evaluated_opportunities) ?? 0,
    mistakeCount: count(data.mistake_count) ?? 0,
    status,
    patterns: Array.isArray(result.patterns)
      ? result.patterns.map(obj).filter((p): p is Data => p !== null).slice(0, 12)
      : [],
  }
}

async function loadReviews(session: Session, signal: AbortSignal): Promise<{reviews: ReviewedGame[]; limited: boolean; skipped: number}> {
  const collected: Data[] = []
  let morePages = false
  for (let page = 0; page < MAX_LIBRARY_PAGES; page++) {
    const listing = obj(await privateJson(session, `/api/v1/games?limit=${PAGE_SIZE}&offset=${page * PAGE_SIZE}`, signal))
    const games = listing?.games ?? listing?.items ?? listing?.results
    if (!Array.isArray(games)) throw new Error('Your game library returned an unexpected response.')
    collected.push(...games.map(obj).filter((g): g is Data => g !== null))
    const total = count(listing?.total) ?? count(listing?.total_count)
    morePages = total !== null ? collected.length < total : games.length === PAGE_SIZE
    if (!morePages) break
  }
  const completed = collected.filter((game) => {
    const status = str(game, 'analysis_status')
    return status === 'completed'
  })
  const selected = completed.slice(0, MAX_REVIEWS)
  const reviews: ReviewedGame[] = []
  let skipped = 0
  // Four concurrent owner-scoped requests at a time avoids overloading FastAPI.
  for (let index = 0; index < selected.length; index += BATCH_SIZE) {
    const chunk = selected.slice(index, index + BATCH_SIZE)
    const fetched = await Promise.allSettled(chunk.map(async (game) => {
      const id = str(game, 'id', 'game_id')
      if (!id || !UUID.test(id)) return null
      return parseReview(game, await privateJson(session, `/api/v1/analysis/games/${encodeURIComponent(id)}`, signal))
    }))
    if (signal.aborted) return { reviews: [], limited: false, skipped: 0 }
    for (const result of fetched) {
      if (result.status === 'fulfilled' && result.value) reviews.push(result.value)
      else skipped++
    }
  }
  return {reviews, limited: morePages || completed.length > MAX_REVIEWS, skipped}
}

const pageCss = `
.dna-page{color:#ecf0ff;max-width:1280px;margin:0 auto}
.dna-head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;margin-bottom:20px}
.dna-head h1{font-size:clamp(28px,3.5vw,40px);line-height:1.15;letter-spacing:-1px;margin:9px 0}
.dna-muted{color:#9daecb;line-height:1.7;font-size:12px}
.dna-sub{font-size:10px;color:#aca6fb;font-weight:850;letter-spacing:1.3px;text-transform:uppercase}
.dna-card{border:1px solid #303950;border-radius:17px;background:#1b2130;padding:20px;min-width:0}
.dna-chooser{display:flex;flex-wrap:wrap;gap:10px;align-items:end}
.dna-chooser label{display:grid;gap:7px;min-width:190px;flex:1;font-size:11px;color:#c5d1e7;font-weight:800}
.dna-chooser input{height:42px;width:100%;border-radius:10px;border:1px solid #3a4660;background:#121928;color:#f1f4ff;padding:0 13px;font-size:12px}
.dna-button{border:1px solid #4a516a;background:#29314b;color:#f1f1ff;border-radius:10px;min-height:41px;padding:10px 13px;display:inline-flex;gap:7px;align-items:center;justify-content:center;text-decoration:none;cursor:pointer;font-size:12px;font-weight:800}
.dna-button:hover{border-color:#9f96ff}.dna-button:disabled{opacity:.55;cursor:not-allowed}
.dna-primary{background:#766aeb;border-color:#877cfe;color:white}
.dna-people{display:flex;flex-wrap:wrap;gap:7px;margin-top:15px}
.dna-chip{border:1px solid #454765;background:#24283e;color:#c9d1eb;border-radius:100px;padding:7px 10px;font-size:11px;cursor:pointer}
.dna-chip[aria-pressed=true]{background:#524b96;color:white;border-color:#a09bff}
.dna-stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:18px 0}
.dna-stat strong{display:block;font-size:26px;margin-top:7px;line-height:1.25}
.dna-grid{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(280px,.8fr);gap:16px;align-items:start}
.dna-title{display:flex;align-items:center;gap:8px;margin:0 0 14px;font-size:17px}
.dna-bar-row{display:grid;grid-template-columns:95px 1fr 33px;gap:10px;align-items:center;margin:11px 0;font-size:12px}
.dna-meter{height:9px;background:#303b55;border-radius:30px;overflow:hidden}
.dna-fill{height:100%;border-radius:30px}
.dna-note{border:1px solid #695b36;background:#322d27;color:#f3d89d;border-radius:11px;padding:13px;font-size:12px;line-height:1.7;margin:12px 0}
.dna-ok{border-color:#3b746b;background:#17342f;color:#b8efdc}
.dna-list{display:grid;gap:10px}
.dna-game{display:flex;gap:12px;align-items:center;justify-content:space-between;border:1px solid #374157;border-radius:12px;padding:13px;background:#20283a}
.dna-game strong{font-size:12px;overflow-wrap:anywhere}.dna-game small{display:block;margin-top:6px;color:#9baeca;font-size:10px}
.dna-pattern{border:1px solid #414967;border-radius:11px;background:#242a40;padding:13px;margin-top:9px}
.dna-pattern strong{font-size:12px}.dna-pattern p{color:#aebdda;font-size:11px;line-height:1.6}
@media(max-width:940px){.dna-grid{grid-template-columns:1fr}.dna-stats{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:540px){.dna-stats{grid-template-columns:1fr 1fr}.dna-stat strong{font-size:22px}.dna-game{align-items:flex-start;flex-direction:column}}
`

export default function DecisionDNAPage({session}: {session: Session}) {
  const [reviews, setReviews] = useState<ReviewedGame[]>([])
  const [loadState, setLoadState] = useState<LoadState>('loading')
  const [loadError, setLoadError] = useState('')
  const [limited, setLimited] = useState(false)
  const [skipped, setSkipped] = useState(0)
  const [refresh, setRefresh] = useState(0)
  const [selectedName, setSelectedName] = useState('')
  const [nameDraft, setNameDraft] = useState('')
  const [fingerprint, setFingerprint] = useState<FingerprintSnapshot | null>(null)
  const [fingerprintState, setFingerprintState] = useState<LoadState>('ready')
  const [fingerprintError, setFingerprintError] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    setLoadState('loading')
    setLoadError('')
    void loadReviews(session, controller.signal).then((result) => {
      if (controller.signal.aborted) return
      setReviews(result.reviews)
      setLimited(result.limited)
      setSkipped(result.skipped)
      if (result.reviews.length) {
        setSelectedName((previous) => previous || result.reviews[0].playerName)
        setNameDraft((previous) => previous || result.reviews[0].playerName)
      }
      setLoadState('ready')
    }).catch((cause) => {
      if (!controller.signal.aborted) {
        setLoadError(cause instanceof Error ? cause.message : 'Saved reviews could not be loaded.')
        setLoadState('error')
      }
    })
    return () => controller.abort()
  }, [session.access_token, session.user.id, refresh])

  useEffect(() => {
    const controller = new AbortController()
    setFingerprint(null)
    setFingerprintError('')
    if (!selectedName) {setFingerprintState('ready');return () => controller.abort()}
    setFingerprintState('loading')
    void privateJson(session, `/api/v1/analysis/fingerprint?player_name=${encodeURIComponent(selectedName)}`, controller.signal)
      .then((value) => {
        if (!controller.signal.aborted) {
          setFingerprint(parseFingerprint(value))
          setFingerprintState('ready')
        }
      }).catch((cause) => {
        if (!controller.signal.aborted) {
          setFingerprintError(cause instanceof Error ? cause.message : 'Fingerprint unavailable.')
          setFingerprintState('error')
        }
      })
    return () => controller.abort()
  }, [selectedName, session.access_token, session.user.id, refresh])

  const playerNames = useMemo(() => [...new Set(reviews.map((review) => review.playerName))]
    .sort((a,b)=>a.localeCompare(b)), [reviews])
  const selected = useMemo(() => reviews.filter((review) => samePlayer(review.playerName, selectedName)), [reviews, selectedName])
  const summary = useMemo(() => {
    const totals = zeroCounts()
    let graded = 0, lossTotal = 0, lossSamples = 0
    for (const game of selected) {
      graded += game.graded
      lossTotal += game.lossTotal
      lossSamples += game.lossSamples
      for (const key of grades) totals[key] += game.counts[key]
    }
    return { totals, graded, lossTotal, lossSamples, flagged: totals.inaccuracy + totals.mistake + totals.blunder }
  }, [selected])
  const goodShare = summary.graded ? 100*(summary.totals.best + summary.totals.good)/summary.graded : null
  const avgCpl = summary.lossSamples ? summary.lossTotal/summary.lossSamples : null

  function choosePlayer(name: string) { setSelectedName(name);setNameDraft(name) }
  function searchPlayer(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (nameDraft.trim().length >= 1 && nameDraft.trim().length <= 100) setSelectedName(nameDraft.trim())
  }

  return <div className="page-body dna-page">
    <style>{pageCss}</style>
    <section className="dna-head">
      <div><div className="dna-sub">Your chess intelligence</div><h1>Discover your Decision DNA.</h1>
        <p className="dna-muted">Review evidence from your own saved Stockfish analyses. Recurring patterns require multiple analyzed games.</p></div>
      <button type="button" className="dna-button" onClick={() => setRefresh((n) => n+1)} disabled={loadState === 'loading'}>
        <RefreshCw size={15}/> Refresh analysis
      </button>
    </section>

    <section className="dna-card">
      <form className="dna-chooser" onSubmit={searchPlayer}>
        <label>Player in saved reviews
          <input maxLength={100} value={nameDraft} onChange={(event: ChangeEvent<HTMLInputElement>)=>setNameDraft(event.target.value)} placeholder="Chess.com or PGN player name"/>
        </label>
        <button className="dna-button dna-primary" type="submit" disabled={!nameDraft.trim()}><Fingerprint size={15}/> Load fingerprint</button>
      </form>
      {playerNames.length>0 && <div className="dna-people" aria-label="Reviewed players">
        {playerNames.map((name) => <button key={name} className="dna-chip" aria-pressed={samePlayer(name, selectedName)} onClick={()=>choosePlayer(name)}>{name}</button>)}
      </div>}
      <p className="dna-muted" style={{marginBottom:0}}>Scores and grades below use saved analyses only. They do not estimate Chess.com Accuracy or infer weaknesses without repeated-game evidence.</p>
    </section>

    {loadState === 'loading' && <p className="dna-muted" role="status"><LoaderCircle size={15}/> Loading your saved reviews…</p>}
    {loadState === 'error' && <div className="dna-note" role="alert"><AlertCircle size={15}/> {loadError}</div>}
    {loadState === 'ready' && (limited || skipped > 0) && <div className="dna-note">
      {limited ? 'Showing a bounded sample of recent saved reviews (up to 12 from the first 40 games). ' : ''}
      {skipped > 0 ? `${skipped} stored reviews could not be read or attributed to a named player. ` : ''}
      This is not a complete career-level history.
    </div>}

    <div className="dna-stats">
      <div className="dna-card dna-stat"><span className="dna-sub"><BookOpen size={13}/> Saved reviews</span><strong>{selected.length}</strong><span className="dna-muted">For the selected player</span></div>
      <div className="dna-card dna-stat"><span className="dna-sub"><Activity size={13}/> Graded decisions</span><strong>{summary.graded}</strong><span className="dna-muted">Across the displayed reviews</span></div>
      <div className="dna-card dna-stat"><span className="dna-sub"><Target size={13}/> Flagged decisions</span><strong>{summary.flagged}</strong><span className="dna-muted">Inaccuracies, mistakes &amp; blunders</span></div>
      <div className="dna-card dna-stat"><span className="dna-sub"><BrainCircuit size={13}/> Average CPL</span><strong>{avgCpl === null ? '—' : avgCpl.toFixed(1)}</strong><span className="dna-muted">Recorded losses only</span></div>
    </div>

    <div className="dna-grid">
      <div style={{display:'grid',gap:16}}>
        <section className="dna-card">
          <h2 className="dna-title"><Activity size={18}/> Graded move overview</h2>
          {summary.graded === 0 ? <p className="dna-muted">No graded decisions for this player in the currently loaded saved reviews. Import and analyze a game first.</p>
          : <>
            <p className="dna-muted">Best/good share: <strong style={{color:'#d9dfef'}}>{goodShare?.toFixed(1)}%</strong> of {summary.graded} graded moves. This is a descriptive count, not a standardized accuracy score.</p>
            {grades.map((grade) => <div key={grade} className="dna-bar-row">
              <span style={{textTransform:'capitalize'}}>{grade === 'inaccuracy' ? 'Inaccuracy' : grade}</span>
              <div className="dna-meter" role="img" aria-label={`${grade}: ${summary.totals[grade]} of ${summary.graded}`}>
                <div className="dna-fill" style={{width:`${100 * summary.totals[grade] / summary.graded}%`,background:colorFor[grade]}}/>
              </div><strong>{summary.totals[grade]}</strong>
            </div>)}
          </>}
        </section>
        <section className="dna-card">
          <h2 className="dna-title"><BookOpen size={18}/> Reviewed games</h2>
          {selected.length === 0 ? <div className="dna-note">No owner-scoped saved review was found for <strong>{selectedName || 'this player'}</strong> in the recent game sample. <Link style={{color:'#d6d0ff'}} to="/games">Open My Games</Link> to import or analyze a game.</div>
          : <div className="dna-list">{selected.map((game) => <div key={game.id} className="dna-game">
            <div><strong>{game.title}</strong><small>{game.playerSide === 'white' ? 'White' : 'Black'} reviewed · {game.plies} half-moves · {game.graded} graded decisions</small></div>
            <Link className="dna-button" to={`/analysis?game_id=${encodeURIComponent(game.id)}`}>Review <ArrowRight size={14}/></Link>
          </div>)}</div>}
        </section>
      </div>
      <div style={{display:'grid',gap:16}}>
        <section className="dna-card">
          <h2 className="dna-title"><Fingerprint size={18}/> Saved Decision Fingerprint</h2>
          {fingerprintState === 'loading' && <p className="dna-muted" role="status"><LoaderCircle size={15}/> Loading latest snapshot…</p>}
          {fingerprintState === 'error' && <div className="dna-note" role="alert">{fingerprintError}</div>}
          {fingerprintState === 'ready' && !fingerprint && <div className="dna-note">No saved Decision Fingerprint snapshot found for this player. A completed analysis can create one.</div>}
          {fingerprint && fingerprintState === 'ready' && <>
            <p className="dna-muted"><strong style={{color:'#ebedfb'}}>Status: {fingerprint.status.replaceAll('_',' ')}</strong></p>
            <p className="dna-muted">Latest saved batch: {fingerprint.analyzedGames} game(s) · {fingerprint.opportunities} opportunities · {fingerprint.mistakeCount} recorded mistakes.</p>
            {fingerprint.analyzedGames < 3 || fingerprint.status === 'insufficient_data'
              ? <div className="dna-note"><AlertCircle size={15}/> Insufficient data for reliable recurring-pattern claims. Reviewing one game at a time does not automatically aggregate those games into a single clustered fingerprint.</div>
              : fingerprint.patterns.length === 0
                ? <div className="dna-note dna-ok"><CheckCircle2 size={15}/> No qualifying recurring weakness patterns were returned by this saved fingerprint batch. This does not mean there are no weaknesses.</div>
                : <div>{fingerprint.patterns.map((pattern, i) => <div className="dna-pattern" key={i}>
                    <strong>{str(pattern, 'label', 'title', 'name') ?? `Verified pattern ${i+1}`}</strong>
                    {str(pattern, 'description', 'summary') && <p>{str(pattern, 'description', 'summary')}</p>}
                    <p>Pattern statistics must meet the backend's sample-size and risk thresholds; inspect more games before relying on a single example.</p>
                  </div>)}</div>}
          </>}
          <p className="dna-muted" style={{marginBottom:0}}>This API returns the latest saved fingerprint for the selected player, not an automatic merge of all prior single-game reviews.</p>
        </section>
        <section className="dna-card">
          <h2 className="dna-title"><Target size={18}/> Next training step</h2>
          <p className="dna-muted">Use the flagged decisions in your saved game reviews to practice verified Stockfish alternatives. With multiple analyzed games, a separate combined analysis can establish recurring Decision DNA patterns.</p>
          <Link className="dna-button dna-primary" to="/training">Open training <ArrowRight size={14}/></Link>
          <p className="dna-muted" style={{display:'flex',alignItems:'center',gap:5,marginBottom:0}}><ShieldCheck size={14}/> Data is read through your authenticated FastAPI account.</p>
        </section>
      </div>
    </div>
  </div>
}
