/**
 * ChessDNA AI — authenticated chess game library.
 *
 * Works with the existing FastAPI game endpoints:
 *   GET  /api/v1/games?limit=20&offset=0
 *   GET  /api/v1/games/{game_id}
 *   POST /api/v1/games/import/pgn (raw PGN body)
 *
 * Only the verified Supabase user's bearer token is sent to the Python API.
 * No browser-side database credentials or service-role keys are used.
 * The backend enforces game ownership and validates PGN moves.
 */
import { useEffect, useRef, useState } from 'react'
import type { ChangeEvent, FormEvent } from 'react'
import type { Session } from '@supabase/supabase-js'
import {
  Activity,
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronRight,
  CloudUpload,
  FileText,
  FolderOpen,
  LoaderCircle,
  RefreshCw,
  Search,
  ShieldCheck,
  Upload,
  X,
  Link2,
  Download,
} from 'lucide-react'
import { Link } from 'react-router'
import { apiBaseUrl } from '../lib/supabase'

const PAGE_SIZE = 20
const MAX_PGN_BYTES = 2 * 1024 * 1024
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

type JsonObject = Record<string, unknown>
type GameRecord = JsonObject & { id: string }
type GameListing = { games: GameRecord[]; total: number | null }
type ImportOutcome = { imported: number; duplicates: number }
type ChessComGame = { pgn: string; url: string | null; white: string; black: string; time_class: string; end_time: number | null }
type ChessComPreview = { username: string; games: ChessComGame[]; scanned_archives: number }
type LibraryNotice = { kind: 'success' | 'error'; message: string }

function objectOf(value: unknown): JsonObject | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as JsonObject
    : null
}

function stringField(value: JsonObject | null, ...keys: string[]): string | null {
  if (!value) return null
  for (const key of keys) {
    const candidate = value[key]
    if (typeof candidate === 'string' && candidate.trim()) return candidate.trim()
  }
  return null
}

function numericField(value: JsonObject | null, ...keys: string[]): number | null {
  if (!value) return null
  for (const key of keys) {
    const candidate = value[key]
    if (typeof candidate === 'number' && Number.isFinite(candidate)) return candidate
  }
  return null
}

function gameHeaders(game: GameRecord): JsonObject | null {
  return objectOf(game.pgn_headers) ?? objectOf(game.headers) ?? objectOf(game.metadata)
}

function gamePlayers(game: GameRecord): { white: string; black: string } {
  const headers = gameHeaders(game)
  return {
    white: stringField(game, 'white_player', 'white_name', 'white') ?? stringField(headers, 'White', 'white') ?? 'White',
    black: stringField(game, 'black_player', 'black_name', 'black') ?? stringField(headers, 'Black', 'black') ?? 'Black',
  }
}

function gameResult(game: GameRecord): string {
  const raw = stringField(game, 'result', 'game_result') ?? stringField(gameHeaders(game), 'Result') ?? '*'
  return raw === '1-0' || raw === '0-1' || raw === '1/2-1/2' ? raw : 'Unfinished'
}

function gameEvent(game: GameRecord): string {
  return stringField(game, 'event', 'event_name', 'tournament')
    ?? stringField(gameHeaders(game), 'Event')
    ?? 'Imported PGN game'
}

function gameDate(game: GameRecord): string {
  const pgnDate = stringField(game, 'played_at', 'game_date', 'date')
    ?? stringField(gameHeaders(game), 'Date')
  if (pgnDate && pgnDate !== '????.??.??') return pgnDate.replaceAll('.', '-')
  const created = stringField(game, 'created_at')
  if (!created) return 'Date unknown'
  const parsed = new Date(created)
  return Number.isNaN(parsed.getTime()) ? 'Date unknown' : parsed.toLocaleDateString()
}

function gamePlyCount(game: GameRecord): string | null {
  const count = numericField(game, 'ply_count', 'total_plies', 'move_count', 'moves_count')
  return count === null ? null : `${count} half-moves`
}

function gameAnalysisStatus(game: GameRecord): string {
  const status = stringField(game, 'analysis_status') ?? 'not_analyzed'
  return status.replaceAll('_', ' ')
}

function parseGamesList(payload: unknown): GameListing {
  const root = objectOf(payload)
  const data = root ? objectOf(root.data) : null
  const source = data ?? root
  if (!source) throw new Error('The game library returned an invalid response.')

  const rawGames = source.games ?? source.items ?? source.results
  if (!Array.isArray(rawGames)) {
    throw new Error('The game list format does not match the frontend. Check the /games API response.')
  }

  const games: GameRecord[] = rawGames.map((raw) => {
    const item = objectOf(raw)
    const id = item ? stringField(item, 'id', 'game_id') : null
    if (!item || !id || !UUID_PATTERN.test(id)) {
      throw new Error('The game list contains an invalid game identifier.')
    }
    return { ...item, id }
  })

  const total = numericField(source, 'total', 'total_count', 'count')
  return { games, total: total !== null && total >= 0 ? total : null }
}

function safeApiError(status: number, payload: unknown): string {
  if (status === 401) return 'Your session could not be authorized. Sign out, then sign in again.'
  if (status === 413) return 'The PGN is too large for this server.'
  if (status === 422) return 'The PGN could not be validated. Check its moves and headers.'
  if (status === 503) return 'The backend or database is temporarily unavailable.'
  const root = objectOf(payload)
  const detail = root?.detail
  if (typeof detail === 'string' && detail.length <= 240) return detail
  return `The request failed (HTTP ${status}).`
}

async function apiRequest(
  path: string,
  accessToken: string,
  options: RequestInit = {},
): Promise<unknown> {
  let response: Response
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      ...options,
      headers: {
        ...options.headers,
        Authorization: `Bearer ${accessToken}`,
      },
    })
  } catch (error) {
    if (options.signal?.aborted) throw error
    throw new Error('Cannot connect to FastAPI. Check that the backend is running on port 8000.')
  }
  const payload: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error(safeApiError(response.status, payload))
  return payload
}

function readImportOutcome(payload: unknown): ImportOutcome {
  const root = objectOf(payload)
  if (!root) throw new Error('The PGN import returned an invalid response.')
  const imported = numericField(root, 'imported_count')
  const duplicates = numericField(root, 'duplicate_count')
  if (imported === null || duplicates === null) {
    throw new Error('The PGN import completed but the result could not be interpreted. Refresh the game library.')
  }
  return { imported, duplicates }
}

function importDescription(outcome: ImportOutcome): string {
  if (outcome.imported === 0 && outcome.duplicates > 0) {
    return `${outcome.duplicates} game${outcome.duplicates === 1 ? ' was' : 's were'} already in your library. No duplicate was created.`
  }
  return `${outcome.imported} new game${outcome.imported === 1 ? '' : 's'} imported${outcome.duplicates ? ` · ${outcome.duplicates} already saved` : ''}.`
}

const gamesCss = `
.games-page .games-head { display:flex; align-items:flex-start; justify-content:space-between; gap:20px; flex-wrap:wrap; margin-bottom:24px; }
.games-page .games-head h1 { font-size:clamp(27px, 3vw, 37px); letter-spacing:-1.3px; margin:8px 0 9px; line-height:1.15; }
.games-page .games-head p { color:#9eafc8; font-size:12px; margin:0; line-height:1.7; max-width:600px; }
.games-page .games-action { display:inline-flex; align-items:center; justify-content:center; gap:8px; cursor:pointer; padding:11px 14px; border:1px solid #38445d; border-radius:10px; background:#20283d; color:#e9eeff; font-size:12px; font-weight:700; transition:background .15s, border-color .15s; }
.games-page .games-action:hover { background:#2a3551; border-color:#6b6be3; }
.games-page .games-action:disabled { opacity:.5; cursor:not-allowed; }
.games-page .games-action--accent { background:#766ced; border-color:#8479fc; color:#fff; }
.games-page .games-action--accent:hover { background:#8880f3; }
.games-page .games-grid { display:grid; grid-template-columns:minmax(0, 1.65fr) minmax(270px, .82fr); gap:18px; align-items:start; }
.games-page .games-panel { border:1px solid #2c354b; border-radius:16px; background:#141b2a; padding:22px; min-width:0; }
.games-page .games-panel__title { display:flex; align-items:center; gap:10px; justify-content:space-between; flex-wrap:wrap; margin-bottom:18px; }
.games-page .games-panel__title h2 { margin:0; font-size:17px; letter-spacing:-.4px; }
.games-page .games-count { color:#9aaaca; font-size:10px; letter-spacing:.4px; }
.games-page .games-search { display:flex; align-items:center; gap:10px; background:#0e1523; border:1px solid #34405a; border-radius:10px; padding:0 12px; color:#8f9fb8; margin-bottom:16px; }
.games-page .games-search input { width:100%; background:transparent; border:none; color:#f2f4ff; outline:none; min-height:43px; font-size:12px; }
.games-page .games-card { background:#191f31; border:1px solid #30384f; padding:16px; border-radius:13px; margin-bottom:11px; }
.games-page .games-card__top { display:flex; align-items:center; justify-content:space-between; gap:12px; }
.games-page .games-card__event { color:#a9a4ff; font-size:10px; letter-spacing:.35px; font-weight:800; overflow-wrap:anywhere; }
.games-page .games-card__result { background:#2c324b; border-radius:7px; padding:6px 9px; color:#d9e3fa; font-weight:800; font-size:11px; flex:none; }
.games-page .games-card h3 { font-size:15px; margin:12px 0 11px; overflow-wrap:anywhere; }
.games-page .games-card__details { display:flex; flex-wrap:wrap; gap:8px 15px; color:#95a4bd; font-size:10px; align-items:center; }
.games-page .games-card__footer { display:flex; flex-wrap:wrap; gap:9px; align-items:center; justify-content:space-between; margin-top:17px; border-top:1px solid #2b3448; padding-top:13px; }
.games-page .games-card__state { font-size:10px; color:#8dd9c0; text-transform:capitalize; }
.games-page .games-card__buttons { display:flex; gap:8px; flex-wrap:wrap; }
.games-page .games-card__buttons .games-action { padding:8px 10px; font-size:11px; }
.games-page .games-upload-icon { display:grid; place-items:center; width:44px; height:44px; background:#292a4e; color:#b7adff; border-radius:12px; margin-bottom:14px; }
.games-page .games-upload-intro { margin:0 0 18px; color:#92a3bf; font-size:11px; line-height:1.7; }
.games-page .games-label { display:block; color:#cbd5e8; font-size:11px; font-weight:750; margin:14px 0 8px; }
.games-page .games-textarea { width:100%; min-height:173px; resize:vertical; padding:13px; background:#0c1523; color:#eaf0ff; border:1px solid #35405a; border-radius:10px; font:11px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace; outline-offset:3px; }
.games-page .games-file { display:block; width:100%; color:#c5d0e9; font-size:11px; }
.games-page .games-file::file-selector-button { margin-right:9px; background:#252d43; color:#d8d9f5; border:1px solid #46516e; padding:9px 11px; border-radius:8px; cursor:pointer; }
.games-page .games-hint { font-size:10px; color:#7888a5; line-height:1.6; margin:8px 0 0; }
.games-page .games-submit { width:100%; margin-top:18px; }
.games-page .games-notice { display:flex; gap:10px; font-size:12px; line-height:1.65; border:1px solid #3f776f; background:#15312f; color:#bbefdf; padding:12px 14px; border-radius:11px; margin-bottom:17px; }
.games-page .games-notice--error { background:#351f2c; border-color:#754150; color:#ffbcc6; }
.games-page .games-empty { display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; min-height:220px; padding:25px; gap:11px; color:#91a0ba; }
.games-page .games-empty h3 { font-size:15px; color:#e4e8f9; margin:0; }
.games-page .games-empty p { font-size:12px; line-height:1.65; margin:0; }
.games-page .games-pagination { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-top:17px; flex-wrap:wrap; font-size:11px; color:#9faec6; }
.games-page .games-detail { margin-top:18px; }
.games-page .games-detail__top { display:flex; align-items:flex-start; justify-content:space-between; gap:8px; }
.games-page .games-detail h2 { margin:7px 0 10px; font-size:17px; }
.games-page .games-detail pre { background:#0a1322; color:#cdd9ee; border:1px solid #303d54; border-radius:10px; padding:14px; white-space:pre-wrap; overflow-wrap:anywhere; max-height:300px; overflow-y:auto; font:11px/1.7 ui-monospace,Consolas,monospace; }
.games-page .chesscom-panel { margin-bottom:18px; }
.games-page .chesscom-controls { display:flex; flex-wrap:wrap; gap:10px; align-items:end; margin-top:15px; }
.games-page .chesscom-field { flex:1; min-width:180px; }
.games-page .chesscom-field input { width:100%; min-height:40px; background:#0e1523; border:1px solid #34405a; border-radius:9px; color:#f2f4ff; padding:10px 12px; font-size:12px; }
.games-page .chesscom-list { display:grid; gap:8px; margin:14px 0; }
.games-page .chesscom-item { display:flex; align-items:center; gap:12px; background:#191f31; border:1px solid #30384f; border-radius:10px; padding:11px; font-size:12px; cursor:pointer; }
.games-page .chesscom-item input {accent-color:#8179ed; width:15px; height:15px;}
.games-page .chesscom-item span {flex:1;}
.games-page .games-detail p { color:#96a8c3; font-size:11px; line-height:1.65; }
@media(max-width:1100px) { .games-page .games-grid {grid-template-columns:1fr;} }
@media(max-width:720px) { .games-page .games-panel {padding:16px;} .games-page .games-head {gap:13px;} .games-page .games-card h3 {font-size:13px;} }
`

export default function GamesPage({ session }: { session: Session }) {
  const [games, setGames] = useState<GameRecord[]>([])
  const [chesscomUser, setChesscomUser] = useState(() => {
    try { return window.localStorage.getItem(`chessdna:chesscom:${session.user.id}`) ?? '' } catch { return '' }
  })
  const [chesscomPreview, setChesscomPreview] = useState<ChessComPreview | null>(null)
  const [chesscomSelection, setChesscomSelection] = useState<number[]>([])
  const [chesscomLoading, setChesscomLoading] = useState(false)
  const [chesscomImporting, setChesscomImporting] = useState(false)
  const [chesscomNotice, setChesscomNotice] = useState<LibraryNotice | null>(null)
  const [total, setTotal] = useState<number | null>(null)
  const [offset, setOffset] = useState(0)
  const [reloadKey, setReloadKey] = useState(0)
  const [loading, setLoading] = useState(true)
  const [listError, setListError] = useState('')
  const [filter, setFilter] = useState('')
  const [pgnText, setPgnText] = useState('')
  const [uploading, setUploading] = useState(false)
  const [notice, setNotice] = useState<LibraryNotice | null>(null)
  const [selected, setSelected] = useState<GameRecord | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')
  const detailController = useRef<AbortController | null>(null)

  // Each new page, token or successful import triggers a fresh private API call.
  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setListError('')

    async function loadGames() {
      try {
        const query = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) })
        const payload = await apiRequest(`/api/v1/games?${query}`, session.access_token, { signal: controller.signal })
        if (controller.signal.aborted) return
        const listing = parseGamesList(payload)
        setGames(listing.games)
        setTotal(listing.total)
      } catch (error) {
        if (controller.signal.aborted) return
        setListError(error instanceof Error ? error.message : 'Could not load your games.')
        setGames([])
      } finally {
        if (!controller.signal.aborted) setLoading(false)
      }
    }

    void loadGames()
    return () => controller.abort()
  }, [session.access_token, offset, reloadKey])

  useEffect(() => () => detailController.current?.abort(), [])

  const normalizedFilter = filter.trim().toLowerCase()
  const visibleGames = normalizedFilter
    ? games.filter((game) => {
      const players = gamePlayers(game)
      return [players.white, players.black, gameEvent(game), gameResult(game), game.id]
        .some((text) => text.toLowerCase().includes(normalizedFilter))
    })
    : games

  const hasNext = total === null ? games.length === PAGE_SIZE : offset + games.length < total
  const rangeText = total === null
    ? `${games.length ? offset + 1 : 0}–${offset + games.length} loaded`
    : `${games.length ? offset + 1 : 0}–${offset + games.length} of ${total}`

  async function handleFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.pgn')) {
      setNotice({ kind: 'error', message: 'Choose a .pgn chess game file.' })
      return
    }
    if (file.size > MAX_PGN_BYTES) {
      setNotice({ kind: 'error', message: 'This file exceeds the 2 MB import limit.' })
      return
    }
    try {
      setPgnText(await file.text())
      setNotice(null)
    } catch {
      setNotice({ kind: 'error', message: 'Could not read that PGN file.' })
    }
  }

  async function handleImport(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (uploading) return
    setNotice(null)
    const content = pgnText.trim()
    const bytes = new TextEncoder().encode(content)
    if (!content) {
      setNotice({ kind: 'error', message: 'Paste PGN text or choose a .pgn file first.' })
      return
    }
    if (bytes.length > MAX_PGN_BYTES) {
      setNotice({ kind: 'error', message: 'PGN exceeds the 2 MB import limit.' })
      return
    }
    setUploading(true)
    try {
      const payload = await apiRequest('/api/v1/games/import/pgn', session.access_token, {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-chess-pgn' },
        body: content,
      })
      const result = readImportOutcome(payload)
      setNotice({ kind: 'success', message: importDescription(result) })
      setPgnText('')
      setOffset(0)
      setReloadKey((value) => value + 1)
    } catch (error) {
      setNotice({ kind: 'error', message: error instanceof Error ? error.message : 'Could not import the PGN.' })
    } finally {
      setUploading(false)
    }
  }

  async function fetchChessCom(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (chesscomLoading || chesscomImporting) return
    setChesscomNotice(null)
    setChesscomPreview(null)
    const username = chesscomUser.trim()
    if (!/^[a-zA-Z0-9_-]{3,25}$/.test(username)) {
      setChesscomNotice({ kind: 'error', message: 'Enter a valid Chess.com username (3–25 letters, digits, underscores or hyphens).' })
      return
    }
    setChesscomLoading(true)
    try {
      const payload = await apiRequest(`/api/v1/chesscom/recent?username=${encodeURIComponent(username)}&limit=10`, session.access_token)
      const response = objectOf(payload)
      const rawGames = response?.games
      if (!response || !Array.isArray(rawGames)) throw new Error('The Chess.com game response was invalid.')
      const preview: ChessComGame[] = rawGames.map((raw) => {
        const record = objectOf(raw)
        if (!record || typeof record.pgn !== 'string' || typeof record.white !== 'string' || typeof record.black !== 'string') {
          throw new Error('Chess.com returned an invalid game record.')
        }
        return {
          pgn: record.pgn, white: record.white, black: record.black,
          time_class: typeof record.time_class === 'string' ? record.time_class : 'unknown',
          url: typeof record.url === 'string' ? record.url : null,
          end_time: typeof record.end_time === 'number' ? record.end_time : null,
        }
      })
      setChesscomPreview({ username, games: preview, scanned_archives: numericField(response, 'scanned_archives') ?? 0 })
      setChesscomSelection(preview.map((_, index) => index))
      try { window.localStorage.setItem(`chessdna:chesscom:${session.user.id}`, username) } catch { /* optional preference */ }
      setChesscomNotice({ kind: 'success', message: preview.length ? `Found ${preview.length} completed standard games. Choose which to import.` : 'No completed standard games found in the latest archives.' })
    } catch (error) {
      setChesscomNotice({ kind: 'error', message: error instanceof Error ? error.message : 'Chess.com fetch failed.' })
    } finally {
      setChesscomLoading(false)
    }
  }

  async function importChessCom() {
    if (!chesscomPreview || chesscomImporting || chesscomSelection.length === 0) return
    setChesscomImporting(true)
    setChesscomNotice(null)
    let imported = 0
    let duplicates = 0
    let failed = 0
    try {
      // Import serially, honoring the existing per-request PGN limits.
      for (const index of chesscomSelection) {
        const record = chesscomPreview.games[index]
        if (!record) continue
        try {
          const result = readImportOutcome(await apiRequest('/api/v1/games/import/pgn', session.access_token, {
            method: 'POST', headers: { 'Content-Type': 'application/x-chess-pgn' }, body: record.pgn,
          }))
          imported += result.imported
          duplicates += result.duplicates
        } catch (error) {
          failed += 1
          if (error instanceof Error && error.message.includes('session could not be authorized')) throw error
        }
      }
      setChesscomNotice({
        kind: failed ? 'error' : 'success',
        message: `${imported} imported, ${duplicates} already saved${failed ? `, ${failed} could not be imported (unsupported or invalid PGN)` : ''}. These games are not analyzed yet.`,
      })
      setOffset(0)
      setReloadKey((value) => value + 1)
    } catch (error) {
      setChesscomNotice({ kind: 'error', message: error instanceof Error ? error.message : 'Chess.com game import failed.' })
    } finally {
      setChesscomImporting(false)
    }
  }

  async function inspectGame(gameId: string) {
    detailController.current?.abort()
    const controller = new AbortController()
    detailController.current = controller
    setSelected(null)
    setDetailError('')
    setDetailLoading(true)
    try {
      const payload = await apiRequest(`/api/v1/games/${encodeURIComponent(gameId)}`, session.access_token, {
        signal: controller.signal,
      })
      if (controller.signal.aborted) return
      const game = objectOf(payload)
      if (!game || stringField(game, 'id') !== gameId) {
        throw new Error('The server returned an unexpected game record.')
      }
      setSelected({ ...game, id: gameId })
    } catch (error) {
      if (!controller.signal.aborted) setDetailError(error instanceof Error ? error.message : 'Could not load game details.')
    } finally {
      if (!controller.signal.aborted) setDetailLoading(false)
    }
  }

  function closeDetails() {
    detailController.current?.abort()
    setSelected(null)
    setDetailLoading(false)
    setDetailError('')
  }

  return (
    <div className="page-body games-page">
      <style>{gamesCss}</style>
      <div className="games-head">
        <div>
          <span className="eyebrow"><BookOpen size={14} /> YOUR PRIVATE GAME LIBRARY</span>
          <h1>Every game. Every lesson.</h1>
          <p>Import your PGNs, review saved games, and choose what to analyze next. Your library is retrieved from your authenticated ChessDNA backend.</p>
        </div>
        <button className="games-action" type="button" disabled={loading} onClick={() => setReloadKey((value) => value + 1)}>
          <RefreshCw size={16} /> Refresh games
        </button>
      </div>

      <section className="games-panel chesscom-panel" aria-label="Chess.com public game import">
        <div className="games-panel__title">
          <h2><Link2 size={18} style={{ verticalAlign: 'middle', marginRight: 8 }} /> Import from Chess.com</h2>
          <span className="games-count">PUBLIC GAMES ONLY</span>
        </div>
        <p className="games-upload-intro">Enter your Chess.com username to preview up to 10 recent completed standard games. No Chess.com password is required. Games are saved to ChessDNA only when you choose Import selected. Independent project; not affiliated with Chess.com.</p>
        <form className="chesscom-controls" onSubmit={(event) => void fetchChessCom(event)}>
          <label className="chesscom-field">
            <span className="games-label" style={{ marginTop: 0 }}>Chess.com username</span>
            <input value={chesscomUser} onChange={(event) => setChesscomUser(event.target.value)} placeholder="Your Chess.com username" autoComplete="off" maxLength={25} />
          </label>
          <button className="games-action games-action--accent" type="submit" disabled={chesscomLoading || chesscomImporting}>
            <RefreshCw size={15} /> {chesscomLoading ? 'Fetching…' : 'Fetch recent games'}
          </button>
        </form>
        {chesscomNotice && <div className={`games-notice ${chesscomNotice.kind === 'error' ? 'games-notice--error' : ''}`} role={chesscomNotice.kind === 'error' ? 'alert' : 'status'} style={{ marginTop: 12 }}>
          {chesscomNotice.kind === 'error' ? <AlertCircle size={16} /> : <CheckCircle2 size={16} />}
          <span>{chesscomNotice.message}</span>
        </div>}
        {chesscomPreview && chesscomPreview.games.length > 0 && <>
          <div className="chesscom-list">
            {chesscomPreview.games.map((game, index) => <label className="chesscom-item" key={`${game.url ?? index}-${index}`}>
              <input type="checkbox" checked={chesscomSelection.includes(index)} disabled={chesscomImporting} onChange={(event) => setChesscomSelection((old) => event.target.checked ? [...old, index].sort((a, b) => a - b) : old.filter((value) => value !== index))} />
              <span><strong>{game.white} vs {game.black}</strong> · {game.time_class} · {game.end_time ? new Date(game.end_time * 1000).toLocaleDateString() : 'Date unavailable'}</span>
            </label>)}
          </div>
          <button className="games-action games-action--accent" type="button" disabled={chesscomImporting || chesscomSelection.length === 0} onClick={() => void importChessCom()}>
            <Download size={16} /> {chesscomImporting ? 'Importing…' : `Import selected (${chesscomSelection.length})`}
          </button>
        </>}
        <p className="games-hint">Only publicly available, finished standard-chess games are fetched; Chess.com may not publish every game immediately. Stockfish reviews will be available through Game analysis in a later step.</p>
      </section>

      <div className="games-grid">
        <section className="games-panel" aria-label="Saved chess games">
          <div className="games-panel__title">
            <h2>My games</h2>
            <span className="games-count">{loading ? 'LOADING…' : rangeText}</span>
          </div>
          <label className="games-search" htmlFor="games-search-input">
            <Search size={17} />
            <input
              id="games-search-input"
              type="search"
              placeholder="Search players or events on this page"
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
            />
          </label>

          {listError && <div className="games-notice games-notice--error" role="alert"><AlertCircle size={17} /> {listError}</div>}
          {loading ? (
            <div className="games-empty" role="status"><LoaderCircle size={28} /><p>Loading your private games…</p></div>
          ) : !listError && visibleGames.length === 0 ? (
            <div className="games-empty"><FolderOpen size={32} /><h3>{filter ? 'No matches on this page' : 'No games on this page'}</h3><p>{filter ? 'Try another player or event, or change pages.' : 'Import your first PGN using the form beside the library.'}</p></div>
          ) : !listError ? visibleGames.map((game) => {
            const { white, black } = gamePlayers(game)
            const plyCount = gamePlyCount(game)
            return (
              <article className="games-card" key={game.id}>
                <div className="games-card__top">
                  <span className="games-card__event">{gameEvent(game)}</span>
                  <span className="games-card__result">{gameResult(game)}</span>
                </div>
                <h3>{white} <span style={{ color: '#8f9cb6', fontWeight: 500 }}>vs</span> {black}</h3>
                <div className="games-card__details">
                  <span>{gameDate(game)}</span>
                  {plyCount && <span>{plyCount}</span>}
                  <span title={game.id}>ID · {game.id.slice(0, 8)}</span>
                </div>
                <div className="games-card__footer">
                  <span className="games-card__state"><CheckCircle2 size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />{gameAnalysisStatus(game)}</span>
                  <div className="games-card__buttons">
                    <button className="games-action" type="button" onClick={() => void inspectGame(game.id)}><FileText size={14} /> Details</button>
                    <Link className="games-action" to={`/analysis?game_id=${encodeURIComponent(game.id)}`} title="Choose this game for the upcoming analysis board">
                      Select for analysis <ChevronRight size={14} />
                    </Link>
                  </div>
                </div>
              </article>
            )
          }) : null}

          {!listError && !loading && (
            <div className="games-pagination">
              <button className="games-action" type="button" disabled={offset === 0} onClick={() => { setOffset((value) => Math.max(0, value - PAGE_SIZE)); closeDetails() }}><ArrowLeft size={14} /> Previous</button>
              <span>Page {Math.floor(offset / PAGE_SIZE) + 1}</span>
              <button className="games-action" type="button" disabled={!hasNext} onClick={() => { setOffset((value) => value + PAGE_SIZE); closeDetails() }}>Next <ArrowRight size={14} /></button>
            </div>
          )}
        </section>

        <aside className="games-panel" aria-label="Import PGN games">
          <div className="games-upload-icon"><CloudUpload size={21} /></div>
          <div className="games-panel__title"><h2>Import chess games</h2></div>
          <p className="games-upload-intro">Choose a PGN file or paste your chess notation. The server validates the moves and safely handles games you've already imported.</p>
          {notice && <div className={`games-notice ${notice.kind === 'error' ? 'games-notice--error' : ''}`} role={notice.kind === 'error' ? 'alert' : 'status'}>{notice.kind === 'error' ? <AlertCircle size={17} /> : <CheckCircle2 size={17} />}<span>{notice.message}</span></div>}
          <form onSubmit={(event) => void handleImport(event)}>
            <label className="games-label" htmlFor="games-pgn-file">Upload .pgn file</label>
            <input className="games-file" id="games-pgn-file" type="file" accept=".pgn,application/x-chess-pgn" onChange={(event) => void handleFile(event)} />
            <label className="games-label" htmlFor="games-pgn-text">Or paste PGN text</label>
            <textarea className="games-textarea" id="games-pgn-text" placeholder={'[Event "Friendly Game"]\n[White "Player One"]\n[Black "Player Two"]\n[Result "*"]\n\n1. e4 e5 2. Nf3 Nc6 *'} value={pgnText} onChange={(event) => setPgnText(event.target.value)} spellCheck={false} />
            <p className="games-hint">Maximum 2 MB per request. PGN content is submitted to your authenticated backend, not directly to Supabase tables.</p>
            <button className="games-action games-action--accent games-submit" type="submit" disabled={uploading}>
              {uploading ? <LoaderCircle size={16} /> : <Upload size={16} />}
              {uploading ? 'Importing…' : 'Import PGN'}
            </button>
          </form>
          <p className="games-hint" style={{ display: 'flex', gap: 7, alignItems: 'center', marginTop: 17 }}><ShieldCheck size={14} /> Only games belonging to your account are shown.</p>
        </aside>
      </div>

      {(selected || detailLoading || detailError) && (
        <section className="games-panel games-detail" aria-label="Selected game details">
          <div className="games-detail__top">
            <div><span className="eyebrow">SELECTED GAME</span><h2>{selected ? `${gamePlayers(selected).white} vs ${gamePlayers(selected).black}` : 'Game details'}</h2></div>
            <button type="button" className="games-action" onClick={closeDetails} aria-label="Close game details"><X size={16} /></button>
          </div>
          {detailLoading ? <p role="status">Loading saved PGN…</p> : detailError ? <div className="games-notice games-notice--error" role="alert"><AlertCircle size={17} />{detailError}</div> : selected ? (
            <>
              <p>{gameEvent(selected)} · {gameDate(selected)} · {gameResult(selected)}</p>
              <pre>{stringField(selected, 'pgn_text', 'normalized_pgn', 'pgn') ?? 'No PGN text included in the detail response.'}</pre>
              <Link className="games-action games-action--accent" to={`/analysis?game_id=${encodeURIComponent(selected.id)}`}><Activity size={16} /> Continue to analysis <ArrowRight size={16} /></Link>
            </>
          ) : null}
        </section>
      )}
    </div>
  )
}
