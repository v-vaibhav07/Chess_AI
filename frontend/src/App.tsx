import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import type { Session } from '@supabase/supabase-js'
import { supabase, supabaseConfigured, apiBaseUrl } from './lib/supabase'
import GamesPage from './pages/GamesPage'
import AnalysisPage from './pages/AnalysisPage'
import TrainingPage from './pages/TrainingPage'
import DecisionDNAPage from './pages/DecisionDNAPage'
import type { LucideIcon } from 'lucide-react'
import {
  Activity,
  ArrowRight,
  BookOpen,
  BrainCircuit,
  CheckCircle2,
  ChevronRight,
  CircleHelp,
  CloudUpload,
  Cpu,
  Fingerprint,
  LayoutDashboard,
  LogOut,
  Mail,
  Eye,
  EyeOff,
  LoaderCircle,
  AlertCircle,
  UserCheck,
  LockKeyhole,
  Menu,
  Settings2,
  ShieldCheck,
  Sparkles,
  Target,
  X,
} from 'lucide-react'
import {
  BrowserRouter,
  Link,
  NavLink,
  Navigate,
  Route,
  Routes,
  useLocation,
} from 'react-router'

type ApiStatus = 'checking' | 'online' | 'offline'

type NavigationItem = {
  to: string
  label: string
  icon: LucideIcon
  description: string
}

const navigation: NavigationItem[] = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, description: 'Your chess workspace' },
  { to: '/games', label: 'My games', icon: BookOpen, description: 'Import and review PGNs' },
  { to: '/analysis', label: 'Game analysis', icon: Activity, description: 'Review moves with Stockfish' },
  { to: '/fingerprint', label: 'Decision DNA', icon: Fingerprint, description: 'Discover recurring patterns' },
  { to: '/training', label: 'Training', icon: Target, description: 'Practice based on weaknesses' },
  { to: '/settings', label: 'Settings', icon: Settings2, description: 'Manage your workspace' },
]

const chessRows = [
  '♜♞♝♛♚♝♞♜',
  '♟♟♟♟♟♟♟♟',
  '........',
  '........',
  '........',
  '........',
  '♙♙♙♙♙♙♙♙',
  '♖♘♗♕♔♗♘♖',
]

function useApiStatus(): ApiStatus {
  const [status, setStatus] = useState<ApiStatus>('checking')

  useEffect(() => {
    const controller = new AbortController()

    async function checkApi() {
      try {
        const response = await fetch(`${apiBaseUrl}/api/v1/health/live`, {
          signal: controller.signal,
        })
        setStatus(response.ok ? 'online' : 'offline')
      } catch {
        if (!controller.signal.aborted) setStatus('offline')
      }
    }

    void checkApi()
    return () => controller.abort()
  }, [])

  return status
}

function BoardPreview() {
  return (
    <div className="board-shell">
      <div className="board-heading">
        <span className="board-heading__dot" />
        <span>BOARD PREVIEW</span>
        <span className="board-heading__pill">STANDARD</span>
      </div>
      <div className="board" role="img" aria-label="Standard chess starting position">
        {chessRows.map((row, rowIndex) =>
          [...row].map((piece, columnIndex) => {
            const isWhitePiece = '♙♖♘♗♕♔'.includes(piece)
            return (
              <div
                key={`${rowIndex}-${columnIndex}`}
                className={`board-square ${(rowIndex + columnIndex) % 2 === 0 ? 'board-square--light' : 'board-square--dark'}`}
              >
                {piece !== '.' && (
                  <span className={isWhitePiece ? 'board-piece board-piece--white' : 'board-piece board-piece--black'}>
                    {piece}
                  </span>
                )}
              </div>
            )
          }),
        )}
      </div>
      <div className="board-caption">
        <span>White to move</span>
        <span>Interactive board coming soon</span>
      </div>
    </div>
  )
}

function OverviewPage({ profileStatus }: { profileStatus: ProfileStatus }) {
  const cards = [
    { icon: BookOpen, label: 'Games in workspace', note: 'Game library integration is next.' },
    { icon: Cpu, label: 'Moves analyzed', note: 'Analysis metrics integration is next.' },
    { icon: Fingerprint, label: 'Decision patterns', note: 'Patterns will appear after multiple game analyses.' },
  ]

  return (
    <div className="page-body">
      <section className="hero">
        <div className="hero-copy">
          <span className="eyebrow"><Sparkles size={14} /> CHESS INTELLIGENCE, PERSONALIZED</span>
          <h1>Know your moves.<br /><span>Understand your mind.</span></h1>
          <p>
            ChessDNA turns your games into clear, actionable insights. Explore every decision,
            find recurring weaknesses, and build a smarter way to improve.
          </p>
          <div className="hero-actions">
            <Link className="button button--primary" to="/games">
              Explore my games <ArrowRight size={17} />
            </Link>
            <Link className="button button--quiet" to="/analysis">
              View analysis <ChevronRight size={17} />
            </Link>
          </div>
          <div className="hero-meta"><ShieldCheck size={15} /> Signed in · Your private chess workspace</div>
        </div>
        <BoardPreview />
      </section>

      <section className="metrics" aria-label="Workspace summary">
        {cards.map((card) => {
          const Icon = card.icon
          return (
            <article className="metric-card" key={card.label}>
              <div className="metric-card__top"><span className="icon-box"><Icon size={19} /></span><span className="metric-card__badge">COMING NEXT</span></div>
              <div className="metric-card__value">—</div>
              <h3>{card.label}</h3>
              <p>{card.note}</p>
            </article>
          )
        })}
      </section>

      <div className="dashboard-grid">
        <section className="surface-card pipeline-card">
          <div className="section-heading">
            <div><span className="section-kicker">UNDER THE HOOD</span><h2>From game to growth</h2></div>
            <span className="status-label"><span className="status-dot" /> Backend foundation verified</span>
          </div>
          <div className="pipeline-list">
            {[
              { icon: CloudUpload, title: 'Import chess games', detail: 'Turn PGN files into structured, searchable game records.' },
              { icon: Cpu, title: 'Analyze with Stockfish', detail: 'Evaluate positions and highlight evaluation losses.' },
              { icon: BrainCircuit, title: 'Discover Decision DNA', detail: 'Compare similar decisions across games for recurring trends.' },
            ].map((step, index) => {
              const Icon = step.icon
              return (
                <div className="pipeline-step" key={step.title}>
                  <span className="pipeline-step__number">0{index + 1}</span>
                  <span className="pipeline-step__icon"><Icon size={19} /></span>
                  <span className="pipeline-step__copy"><strong>{step.title}</strong><small>{step.detail}</small></span>
                  <CheckCircle2 size={17} className="pipeline-step__check" aria-label="Backend implemented" />
                </div>
              )
            })}
          </div>
          <p className="pipeline-footnote">Backend services verified. Your secure account is now connected; game data integration is next.</p>
        </section>

        <section className="surface-card getting-started">
          <div className="section-heading"><div><span className="section-kicker">YOUR NEXT MOVE</span><h2>Build your workspace</h2></div></div>
          <div className="setup-graphic"><span className="setup-graphic__orb"><Fingerprint size={41} strokeWidth={1.5} /></span></div>
          <h3>Start with your own games.</h3>
          <p style={{ color: profileStatus === 'ready' ? '#6ed7b1' : '#a8b6cc', marginTop: 6 }}>
            {profileStatus === 'ready' ? '✓ Supabase player profile verified' : profileStatus === 'loading' ? 'Checking your player profile…' : profileStatus === 'missing' ? 'Your account needs a player profile.' : 'Player profile is currently unavailable.'}
          </p>
          <p>Your account is connected. Next, we’ll connect your saved PGN games and Stockfish results to this workspace.</p>
          <Link className="text-link" to="/games">See the game workspace <ArrowRight size={16} /></Link>
        </section>
      </div>
    </div>
  )
}

type ProfileStatus = 'loading' | 'ready' | 'missing' | 'unavailable'

function useProfileStatus(session: Session): ProfileStatus {
  const [status, setStatus] = useState<ProfileStatus>('loading')

  useEffect(() => {
    const controller = new AbortController()
    setStatus('loading')

    async function checkProfile() {
      try {
        const response = await fetch(`${apiBaseUrl}/api/v1/players/me`, {
          headers: { Authorization: `Bearer ${session.access_token}` },
          signal: controller.signal,
        })
        if (controller.signal.aborted) return
        setStatus(response.ok ? 'ready' : response.status === 404 ? 'missing' : 'unavailable')
      } catch {
        if (!controller.signal.aborted) setStatus('unavailable')
      }
    }

    void checkProfile()
    return () => controller.abort()
  }, [session.access_token])

  return status
}


function AppShell({ session }: { session: Session }) {
  const [menuOpen, setMenuOpen] = useState(false)
  const apiStatus = useApiStatus()
  const profileStatus = useProfileStatus(session)
  const [signOutError, setSignOutError] = useState('')
  const userEmail = session.user.email ?? 'ChessDNA player'
  const userLabel = userEmail.split('@')[0] || 'Player'
  const avatarLetter = userLabel.charAt(0).toUpperCase() || 'P'

  async function handleSignOut() {
    setSignOutError('')
    const { error } = await supabase!.auth.signOut()
    if (error) setSignOutError('Could not sign out. Please try again.')
  }
  const { pathname } = useLocation()
  const currentPage = navigation.find((item) => item.to === pathname)?.label ?? 'ChessDNA'

  return (
    <div className="app-shell">
      {menuOpen && <button className="mobile-backdrop" aria-label="Close navigation" onClick={() => setMenuOpen(false)} />}
      <aside className={`sidebar ${menuOpen ? 'sidebar--open' : ''}`}>
        <Link to="/" className="brand" onClick={() => setMenuOpen(false)}>
          <span className="brand__symbol"><BrainCircuit size={22} strokeWidth={2.15} /></span>
          <span className="brand__name">chess<span>DNA</span><small>INTELLIGENCE STUDIO</small></span>
        </Link>
        <div className="sidebar__group-label">WORKSPACE</div>
        <nav className="sidebar__nav" aria-label="Main navigation">
          {navigation.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              end={to === '/'}
              to={to}
              onClick={() => setMenuOpen(false)}
              className={({ isActive }) => `nav-link ${isActive ? 'nav-link--active' : ''}`}
            >
              <Icon size={19} strokeWidth={1.85} /><span>{label}</span>
              {to === '/fingerprint' && <span className="nav-link__new">AI</span>}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar__bottom">
          <div className="sidebar-tip"><span><Sparkles size={17} /></span><strong>Play with purpose.</strong><p>Better chess starts with understanding your decisions.</p></div>
          <button type="button" className="nav-link" onClick={() => void handleSignOut()} style={{ width: '100%', cursor: 'pointer', background: 'transparent', textAlign: 'left' }}><LogOut size={18} /><span>Sign out</span></button>
          {signOutError && <small role="alert" style={{ color: '#ffacb1', padding: 10 }}>{signOutError}</small>}
          <div className="account"><div className="account__avatar">{avatarLetter}</div><div style={{ minWidth: 0 }}><strong style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={userEmail}>{userLabel}</strong><small>{profileStatus === 'ready' ? 'Profile verified' : profileStatus === 'loading' ? 'Checking profile…' : profileStatus === 'missing' ? 'Profile not created' : 'Profile unavailable'}</small></div><UserCheck size={15} /></div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar__left">
            <button type="button" className="menu-button" aria-label="Open navigation" aria-expanded={menuOpen} onClick={() => setMenuOpen(!menuOpen)}>{menuOpen ? <X size={21} /> : <Menu size={21} />}</button>
            <div><span className="topbar__overline">WORKSPACE /</span><span className="topbar__title">{currentPage}</span></div>
          </div>
          <div className="topbar__right">
            <span className={`api-badge api-badge--${apiStatus}`}><span /> API {apiStatus === 'online' ? 'online' : apiStatus === 'offline' ? 'offline' : 'checking'}</span>
            <span className="topbar__divider" />
            <span className="topbar__avatar" title={userEmail}>{avatarLetter}</span>
          </div>
        </header>
        <main className="content">
          <Routes>
            <Route path="/" element={<OverviewPage profileStatus={profileStatus} />} />
            <Route path="/games" element={<GamesPage session={session} />} />
            <Route path="/analysis" element={<AnalysisPage session={session} />} />
            <Route path="/fingerprint" element={<DecisionDNAPage session={session} />} />
            <Route path="/training" element={<TrainingPage session={session} />} />
            <Route path="/settings" element={<SettingsPage session={session} profileStatus={profileStatus} onSignOut={handleSignOut} />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
        <footer className="footer"><span>© ChessDNA AI · Build your advantage.</span><span><CircleHelp size={14} /> Early development preview</span></footer>
      </div>
    </div>
  )
}

function SettingsPage({ session, profileStatus, onSignOut }: {
  session: Session
  profileStatus: ProfileStatus
  onSignOut: () => Promise<void>
}) {
  return (
    <div className="page-body">
      <section className="feature-banner">
        <div className="feature-banner__icon"><ShieldCheck size={30} /></div>
        <span className="eyebrow">SECURE ACCOUNT</span>
        <h1>Your ChessDNA account.</h1>
        <p>You are signed in with Supabase Authentication. Your backend verifies the JWT before returning private data.</p>
        <span className="feature-banner__tag"><UserCheck size={15} /> Authenticated session</span>
      </section>
      <section className="surface-card feature-next" style={{ maxWidth: 780 }}>
        <div className="section-heading"><div><span className="section-kicker">ACCOUNT DETAILS</span><h2>Signed-in workspace</h2></div></div>
        <div className="feature-steps">
          <div className="feature-step"><Mail size={17} /><p><strong>Email:</strong> {session.user.email ?? 'Not available'}</p><CheckCircle2 size={17} /></div>
          <div className="feature-step"><UserCheck size={17} /><p><strong>Player profile:</strong> {profileStatus === 'ready' ? 'Verified in backend' : profileStatus === 'loading' ? 'Checking…' : profileStatus === 'missing' ? 'Not created yet' : 'Cannot be reached at the moment'}</p>{profileStatus === 'ready' ? <CheckCircle2 size={17} /> : <AlertCircle size={17} />}</div>
        </div>
        <button type="button" className="button button--outline" onClick={() => void onSignOut()}><LogOut size={17} /> Sign out</button>
      </section>
    </div>
  )
}

const inputStyle = {
  width: '100%',
  padding: '13px 15px',
  color: '#eff3ff',
  background: '#0d1729',
  border: '1px solid #36435c',
  borderRadius: 10,
  outlineOffset: 3,
  fontSize: 14,
} as const

function LoginPage() {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [errorMessage, setErrorMessage] = useState('')
  const apiStatus = useApiStatus()

  async function handleLogin(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!supabase || submitting) return
    setErrorMessage('')
    setSubmitting(true)

    try {
      const { error } = await supabase.auth.signInWithPassword({
        email: email.trim(),
        password,
      })
      if (error) {
        setErrorMessage(error.message === 'Invalid login credentials'
          ? 'Invalid email or password. Use your Supabase test account.'
          : error.message)
      } else {
        setPassword('')
      }
    } catch {
      setErrorMessage('Could not connect to Supabase. Check your internet connection.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div style={{ minHeight: '100vh', background: 'radial-gradient(circle at 50% 13%, #242547, transparent 45%), #090d15', display: 'grid', placeItems: 'center', padding: 20 }}>
      <div style={{ width: 'min(460px, 100%)' }}>
        <div className="brand" style={{ justifyContent: 'center', padding: '5px 0 27px' }}>
          <span className="brand__symbol"><BrainCircuit size={23} /></span>
          <span className="brand__name">chess<span>DNA</span><small>INTELLIGENCE STUDIO</small></span>
        </div>
        <div className="surface-card" style={{ padding: '32px clamp(22px, 6vw, 36px)', borderColor: '#34375b', boxShadow: '0 30px 85px rgba(0,0,0,.35)' }}>
          <div className="eyebrow"><ShieldCheck size={15} /> PRIVATE CHESS WORKSPACE</div>
          <h1 style={{ fontSize: 30, letterSpacing: -1.2, margin: '15px 0 10px' }}>Welcome back.</h1>
          <p style={{ fontSize: 13, color: '#a3b0c8', lineHeight: 1.7, marginBottom: 28 }}>Sign in with your existing ChessDNA Supabase test account to unlock your private dashboard.</p>
          <form onSubmit={(event) => void handleLogin(event)}>
            <label htmlFor="login-email" style={{ display: 'block', color: '#c7d1e5', fontSize: 12, fontWeight: 700, marginBottom: 8 }}>Email address</label>
            <input id="login-email" type="email" autoComplete="username" required maxLength={254} value={email} onChange={event => setEmail(event.target.value)} placeholder="you@example.com" style={{ ...inputStyle, marginBottom: 19 }} />
            <label htmlFor="login-password" style={{ display: 'block', color: '#c7d1e5', fontSize: 12, fontWeight: 700, marginBottom: 8 }}>Password</label>
            <div style={{ display: 'flex', alignItems: 'center', position: 'relative' }}>
              <input id="login-password" type={showPassword ? 'text' : 'password'} autoComplete="current-password" required value={password} onChange={event => setPassword(event.target.value)} placeholder="Enter your password" style={{ ...inputStyle, paddingRight: 56 }} />
              <button type="button" aria-label={showPassword ? 'Hide password' : 'Show password'} onClick={() => setShowPassword(value => !value)} style={{ border: 0, background: 'transparent', color: '#a9b5d0', position: 'absolute', right: 12, cursor: 'pointer', padding: 7 }}>{showPassword ? <EyeOff size={18} /> : <Eye size={18} />}</button>
            </div>
            {errorMessage && <p role="alert" style={{ color: '#ffb3b9', background: '#3a1b2a', border: '1px solid #703747', borderRadius: 9, padding: 12, fontSize: 12, margin: '18px 0 0' }}>{errorMessage}</p>}
            <button type="submit" className="button button--primary" disabled={submitting} style={{ width: '100%', marginTop: 23, cursor: submitting ? 'wait' : 'pointer', opacity: submitting ? .75 : 1 }}>{submitting ? <LoaderCircle size={17} /> : <LockKeyhole size={17} />}{submitting ? 'Signing in…' : 'Sign in securely'}<ArrowRight size={16} /></button>
          </form>
          <p style={{ fontSize: 11, color: '#7c8ea9', margin: '22px 0 0', lineHeight: 1.6 }}>Don’t have a test account? Create one from Supabase Dashboard → Authentication → Users. Never enter your database password here.</p>
        </div>
        <div style={{ textAlign: 'center', marginTop: 21, color: '#7f8ca4', fontSize: 11 }}>Backend API: {apiStatus === 'online' ? '● Online' : apiStatus === 'checking' ? 'Checking…' : '● Offline'}</div>
      </div>
    </div>
  )
}

function AppMessage({ title, message, canSignOut = false }: { title: string; message: string; canSignOut?: boolean }) {
  return (
    <div style={{ minHeight: '100vh', display: 'grid', placeItems: 'center', padding: 24, background: '#090d15' }}>
      <div className="surface-card" style={{ width: 'min(460px, 100%)', textAlign: 'center', padding: 36 }}>
        <BrainCircuit size={37} style={{ margin: '0 auto 19px', color: '#a99cff' }} />
        <h1 style={{ fontSize: 24, margin: '0 0 12px' }}>{title}</h1>
        <p style={{ fontSize: 13, color: '#a5b3cc', lineHeight: 1.7, marginBottom: 24 }}>{message}</p>
        {canSignOut && <button className="button button--outline" type="button" onClick={() => void supabase?.auth.signOut()}><LogOut size={17} /> Sign out and retry</button>}
      </div>
    </div>
  )
}

export default function App() {
  const [session, setSession] = useState<Session | null>(null)
  const [authStatus, setAuthStatus] = useState<'loading' | 'verified' | 'signed-out' | 'error'>('loading')

  useEffect(() => {
    if (!supabase) {
      setAuthStatus('signed-out')
      return
    }

    const client = supabase
    let active = true
    const { data: { subscription } } = client.auth.onAuthStateChange((_event, newSession) => {
      if (!active) return
      setSession(newSession)
      if (!newSession) setAuthStatus('signed-out')
    })

    // Supabase restores the existing browser session automatically.
    // The user record is verified separately before opening the workspace.
    void client.auth.getSession().then(({ data, error }) => {
      if (!active) return
      if (error) {
        setSession(null)
        setAuthStatus('signed-out')
      } else {
        setSession(data.session)
        if (!data.session) setAuthStatus('signed-out')
      }
    }).catch(() => {
      if (active) setAuthStatus('signed-out')
    })

    return () => { active = false; subscription.unsubscribe() }
  }, [])

  useEffect(() => {
    if (!session || !supabase) return
    let active = true
    const client = supabase
    setAuthStatus('loading')

    // Unlike a decoded session user, getUser() verifies the session
    // against Supabase Auth before showing authenticated routes.
    void client.auth.getUser().then(({ data, error }) => {
      if (!active) return
      setAuthStatus(!error && data.user?.id === session.user.id ? 'verified' : 'error')
    }).catch(() => { if (active) setAuthStatus('error') })

    return () => { active = false }
  }, [session?.access_token, session?.user.id])

  if (!supabaseConfigured) return <AppMessage title="Supabase setup required" message="Add VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY to frontend/.env.local, then restart Vite. Use only your project's public key." />
  if (authStatus === 'loading') return <AppMessage title="Securing your workspace" message="Checking your Supabase session…" />
  if (authStatus === 'error') return <AppMessage title="Unable to verify your session" message="Check your connection and try signing in again. No private chess data has been loaded." canSignOut />
  if (!session) return <LoginPage />

  return <BrowserRouter><AppShell session={session} /></BrowserRouter>
}
