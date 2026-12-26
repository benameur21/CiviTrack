import React, { useEffect, useMemo, useState } from 'react'
import {
  AlertIcon,
  ArrowRightIcon,
  BuildingIcon,
  ChartIcon,
  CheckCircleIcon,
  ClockIcon,
  CloseIcon,
  CopyCheckIcon,
  CpuIcon,
  GlobeIcon,
  InboxIcon,
  LayersIcon,
  LockIcon,
  LogoIcon,
  LogoutIcon,
  MapPinIcon,
  MenuIcon,
  MessageIcon,
  MoonIcon,
  PlusIcon,
  RefreshIcon,
  SearchIcon,
  SendIcon,
  ShieldCheckIcon,
  SparklesIcon,
  SunIcon,
  TagIcon,
} from './components/Icons.jsx'

const TOKEN_KEY = 'ccnlp_token'
const THEME_KEY = 'civitrack_theme'

const EXAMPLES = [
  {
    lang: 'EN',
    label: 'Public lighting',
    text: "There's been no public lighting in our street for three days, and it is becoming dangerous at night.",
  },
  {
    lang: 'EN',
    label: 'Water leak + street',
    text: 'Major water pipe leak flooding the basement on Oakwood Avenue, ZIP 11201.',
  },
  {
    lang: 'FR',
    label: 'Éclairage public',
    text: "Il n'y a plus d'éclairage public dans la Avenue Habib Bourguiba depuis 3 jours et c'est dangereux la nuit.",
  },
  {
    lang: 'AR',
    label: 'إنارة عمومية',
    text: 'لا توجد إنارة عمومية في شارعنا منذ ثلاثة أيام والوضع خطير ليلاً',
  },
]

const STAGES = [
  {
    num: '01',
    icon: MessageIcon,
    title: 'Natural-Language Submission',
    desc: 'Citizens submit free-text complaints in English, French, or Arabic without memorizing forms or department codes.',
    tag: 'EN · FR · AR Detection',
  },
  {
    num: '02',
    icon: LayersIcon,
    title: 'Hybrid NLP Classification',
    desc: 'Fine-tuned DistilBERT classifies the issue, cross-checked by multilingual FAISS similarity search over real NYC 311 records.',
    tag: 'DistilBERT + FAISS-RAG',
  },
  {
    num: '03',
    icon: SparklesIcon,
    title: 'Priority & Action Reasoning',
    desc: 'Deterministic safety rules combine with Groq LLM reasoning to assign urgency, extract locations, and propose actions.',
    tag: 'Rules + Groq LLM',
  },
  {
    num: '04',
    icon: ShieldCheckIcon,
    title: 'Human Verification & Audit',
    desc: 'Authorized municipal staff review recommendations, override priority or status, and preserve a transparent audit trail.',
    tag: 'JWT + Role Guard',
  },
]

const STATUSES = ['New', 'In Review', 'Assigned', 'Resolved']
const PRIORITIES = ['Critical', 'High', 'Medium', 'Low']

const STATUS_CLASS = {
  New: 'status-New',
  'In Review': 'status-InReview',
  Assigned: 'status-Assigned',
  Resolved: 'status-Resolved',
}

function initials(name = '') {
  return (
    name
      .split(' ')
      .filter(Boolean)
      .slice(0, 2)
      .map((p) => p[0].toUpperCase())
      .join('') || 'U'
  )
}

function formatDate(iso) {
  if (!iso) return ''
  try {
    return new Date(iso).toLocaleDateString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return ''
  }
}

export default function App() {
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem(THEME_KEY)
    if (saved === 'light' || saved === 'dark') return saved
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  })
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) || '')

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    localStorage.setItem(THEME_KEY, theme)
  }, [theme])

  const toggleTheme = () => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))
  const [user, setUser] = useState(null)
  const [authLoading, setAuthLoading] = useState(Boolean(localStorage.getItem(TOKEN_KEY)))
  const [health, setHealth] = useState(null)
  const [toast, setToast] = useState(null)
  const [mobileNavOpen, setMobileNavOpen] = useState(false)

  // Auth modal state
  const [authOpen, setAuthOpen] = useState(false)
  const [authMode, setAuthMode] = useState('login')
  const [authName, setAuthName] = useState('')
  const [authEmail, setAuthEmail] = useState('')
  const [authPassword, setAuthPassword] = useState('')
  const [authError, setAuthError] = useState('')
  const [authSubmitting, setAuthSubmitting] = useState(false)

  // Workspace state
  const [tab, setTab] = useState('submit')
  const [text, setText] = useState(EXAMPLES[0].text)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)

  const [complaints, setComplaints] = useState([])
  const [allComplaints, setAllComplaints] = useState([])
  const [refreshing, setRefreshing] = useState(false)
  const [search, setSearch] = useState('')
  const [filterPriority, setFilterPriority] = useState('')
  const [filterStatus, setFilterStatus] = useState('')
  const [sortBy, setSortBy] = useState('priority')
  const [selectedComplaint, setSelectedComplaint] = useState(null)

  const [analytics, setAnalytics] = useState(null)

  const notify = (message, kind = 'info') => {
    setToast({ message, kind })
    setTimeout(() => setToast(null), 3200)
  }

  const openAuth = (mode = 'login') => {
    setAuthMode(mode)
    setAuthError('')
    setAuthOpen(true)
  }

  // Close modals/drawers on Escape
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') {
        setAuthOpen(false)
        setSelectedComplaint(null)
        setMobileNavOpen(false)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const apiFetch = async (url, options = {}) => {
    const headers = { ...(options.headers || {}) }
    if (token) headers.Authorization = `Bearer ${token}`
    const resp = await fetch(url, { ...options, headers })
    if (resp.status === 401 && token) {
      localStorage.removeItem(TOKEN_KEY)
      setToken('')
      setUser(null)
    }
    return resp
  }

  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth(null))
  }, [])

  useEffect(() => {
    if (!token) {
      setAuthLoading(false)
      return
    }
    apiFetch('/api/auth/me')
      .then(async (r) => {
        if (!r.ok) throw new Error('unauthorized')
        const u = await r.json()
        setUser(u)
        setTab((prev) => (prev === 'submit' && (u.role === 'admin' || u.role === 'staff') ? 'dashboard' : prev))
      })
      .catch(() => {
        localStorage.removeItem(TOKEN_KEY)
        setToken('')
        setUser(null)
      })
      .finally(() => setAuthLoading(false))
  }, [token])

  const isStaff = user?.role === 'staff' || user?.role === 'admin'

  const loadComplaints = async (showSpin = false) => {
    if (showSpin) setRefreshing(true)
    try {
      const params = new URLSearchParams()
      if (filterPriority) params.set('priority', filterPriority)
      if (filterStatus) params.set('status', filterStatus)
      if (search.trim()) params.set('search', search.trim())
      params.set('sort_by', sortBy)
      const [filteredRes, allRes] = await Promise.all([
        apiFetch(`/api/complaints?${params.toString()}`),
        apiFetch('/api/complaints?sort_by=priority'),
      ])
      if (filteredRes.ok) setComplaints(await filteredRes.json())
      if (allRes.ok) setAllComplaints(await allRes.json())
    } finally {
      if (showSpin) setRefreshing(false)
    }
  }

  const loadAnalytics = async () => {
    if (!isStaff) return
    const r = await apiFetch('/api/analytics')
    if (r.ok) setAnalytics(await r.json())
  }

  useEffect(() => {
    if (!user) return
    loadComplaints()
    if (isStaff && tab === 'analytics') loadAnalytics()
  }, [user, tab, filterPriority, filterStatus, sortBy, search])

  const stats = useMemo(() => {
    const total = allComplaints.length
    const urgent = allComplaints.filter(
      (c) => (c.priority_level === 'Critical' || c.priority_level === 'High') && c.status !== 'Resolved'
    ).length
    const active = allComplaints.filter((c) => c.status !== 'Resolved').length
    const resolved = allComplaints.filter((c) => c.status === 'Resolved').length
    const rate = total ? Math.round((resolved / total) * 100) : 0
    return { total, urgent, active, resolved, rate }
  }, [allComplaints])

  const handleAuthSubmit = async (e) => {
    e.preventDefault()
    setAuthError('')
    setAuthSubmitting(true)
    try {
      const endpoint = authMode === 'login' ? '/api/auth/login' : '/api/auth/register'
      const body =
        authMode === 'login'
          ? { email: authEmail, password: authPassword }
          : { full_name: authName, email: authEmail, password: authPassword }
      const r = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      const data = await r.json()
      if (!r.ok) {
        setAuthError(data.detail || 'Authentication failed')
        return
      }
      localStorage.setItem(TOKEN_KEY, data.access_token)
      setToken(data.access_token)
      setUser(data.user)
      setAuthOpen(false)
      setAuthPassword('')
      setTab(data.user.role === 'admin' || data.user.role === 'staff' ? 'dashboard' : 'submit')
      notify(`Welcome to CiviTrack, ${data.user.full_name}`)
    } catch {
      setAuthError('Cannot reach backend server on port 8000.')
    } finally {
      setAuthSubmitting(false)
    }
  }

  const handleLogout = () => {
    localStorage.removeItem(TOKEN_KEY)
    setToken('')
    setUser(null)
    setResult(null)
    setComplaints([])
    setAllComplaints([])
    setAnalytics(null)
    setSelectedComplaint(null)
    notify('Signed out of CiviTrack')
  }

  const handleAnalyze = async (e) => {
    e.preventDefault()
    if (!text.trim()) return
    setLoading(true)
    try {
      const r = await apiFetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(data.detail || `Error ${r.status}`)
      setResult(data)
      loadComplaints()
      notify(`Complaint #${data.id} routed to ${data.responsible_department}`)
    } catch (err) {
      notify(err.message || 'Analysis failed', 'error')
    } finally {
      setLoading(false)
    }
  }

  const updateComplaint = async (id, patch) => {
    const r = await apiFetch(`/api/complaints/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    })
    if (r.ok) {
      const updated = await r.json()
      notify(`Updated complaint #${id}`)
      if (selectedComplaint?.id === id) setSelectedComplaint(updated)
      loadComplaints()
      if (isStaff && tab === 'analytics') loadAnalytics()
    } else {
      notify('Could not update complaint', 'error')
    }
  }

  const resetFilters = () => {
    setSearch('')
    setFilterPriority('')
    setFilterStatus('')
    setSortBy('priority')
  }

  const hasFilters = Boolean(search || filterPriority || filterStatus)

  const goTab = (next) => {
    setTab(next)
    setMobileNavOpen(false)
  }

  if (authLoading) {
    return (
      <div style={{ minHeight: '100vh', display: 'grid', placeItems: 'center', background: 'var(--navy-900)', color: '#fff' }}>
        <div style={{ textAlign: 'center' }}>
          <div className="brand-mark" style={{ width: 48, height: 48, margin: '0 auto 14px' }}>
            <LogoIcon size={26} />
          </div>
          <div style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: '1.1rem' }}>Loading CiviTrack…</div>
        </div>
      </div>
    )
  }

  /* ===================== PUBLIC LANDING PAGE ===================== */
  if (!user) {
    return (
      <div>
        <header className="landing-nav">
          <div className="landing-nav-inner">
            <a className="brand" href="#top">
              <div className="brand-mark"><LogoIcon size={20} /></div>
              <div>
                <div className="brand-name">CiviTrack</div>
                <div className="brand-sub">Civic NLP Triage</div>
              </div>
            </a>
            <div className="nav-links">
              <a className="nav-link hide-sm" href="#how-it-works">How It Works</a>
              <a className="nav-link hide-sm" href="#architecture">Architecture</a>
              <button className="nav-link" onClick={() => openAuth('login')}>Sign In</button>
              <button
                className="theme-toggle on-dark"
                onClick={toggleTheme}
                aria-label="Toggle light or dark mode"
                title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              >
                {theme === 'dark' ? <SunIcon size={17} /> : <MoonIcon size={17} />}
              </button>
              <button className="btn-teal sm" onClick={() => openAuth('register')}>
                Get Started
                <ArrowRightIcon size={15} />
              </button>
            </div>
          </div>
        </header>

        <section className="hero-band" id="top">
          <div className="hero-grid-bg" />
          <div className="hero-inner">
            <div className="fade-up">
              <div className="hero-eyebrow">
                <span className="hero-dot" />
                AI-Assisted Municipal Triage
              </div>
              <h1 className="hero-title">
                Intelligent Citizen Complaint{' '}
                <span className="accent">Routing &amp; Prioritization</span>
              </h1>
              <p className="hero-desc">
                CiviTrack helps public administrations read, classify, prioritize, locate, and
                route natural-language citizen complaints transparently — with human verification
                and full audit trails at every step.
              </p>
              <div className="hero-ctas">
                <button className="btn-teal lg" onClick={() => openAuth('register')}>
                  Submit a Complaint
                  <ArrowRightIcon size={17} />
                </button>
                <button className="btn-outline-light" onClick={() => openAuth('login')}>
                  <LockIcon size={16} />
                  Staff Triage Sign In
                </button>
              </div>
              <div className="trust-strip">
                <span className="trust-item"><LayersIcon size={15} /> 24,000 real NYC 311 records</span>
                <span className="trust-item"><GlobeIcon size={15} /> English · French · Arabic</span>
                <span className="trust-item"><ShieldCheckIcon size={15} /> JWT + bcrypt secured</span>
              </div>
            </div>

            <div className="example-card fade-up">
              <div className="example-head">
                <span className="example-eyebrow">
                  <span className="live-dot" />
                  Live Example Analysis
                </span>
                <span className="priority-pill-hero">
                  <AlertIcon size={13} />
                  High Priority
                </span>
              </div>
              <div className="example-quote">
                “There has been no public lighting in our street for three days, and it is becoming dangerous at night.”
              </div>
              <div className="example-grid">
                <div className="mini-card">
                  <div className="mini-label"><TagIcon size={12} /> Predicted Category</div>
                  <div className="mini-val">Public Lighting</div>
                </div>
                <div className="mini-card teal">
                  <div className="mini-label"><BuildingIcon size={12} /> Recommended Dept.</div>
                  <div className="mini-val">Municipal Services</div>
                </div>
              </div>
              <div className="example-meta-row">
                <span className="meta-chip"><CopyCheckIcon size={12} /> 12 related complaints</span>
                <span className="meta-chip"><MapPinIcon size={12} /> Auto location extraction</span>
              </div>
              <div className="example-action">
                <span className="mini-label"><SparklesIcon size={12} /> Suggested Action</span>
                <strong>
                  Inspection and maintenance — prioritize urgent night-time lighting restoration.
                </strong>
              </div>
              <div className="example-rationale">
                <strong>Rationale:</strong> Lighting failure has continued for several days and creates a potential safety concern. AI predictions are assistive recommendations verified by municipal staff.
              </div>
            </div>
          </div>
        </section>

        <section className="how-section" id="how-it-works">
          <div className="section-head">
            <span className="section-eyebrow">Four-Stage Pipeline</span>
            <h2>How CiviTrack Works</h2>
            <p>
              From natural-language submission to audited municipal resolution in four transparent stages.
            </p>
          </div>
          <div className="stages-grid">
            {STAGES.map((stage) => {
              const Icon = stage.icon
              return (
                <div className="stage-card" key={stage.num}>
                  <div className="stage-top">
                    <div className="stage-icon"><Icon size={20} /></div>
                    <span className="stage-num">{stage.num}</span>
                  </div>
                  <h3>{stage.title}</h3>
                  <p>{stage.desc}</p>
                  <span className="stage-tag">{stage.tag}</span>
                </div>
              )
            })}
          </div>
        </section>

        <section className="arch-band" id="architecture">
          <div className="arch-inner">
            <div className="section-head" style={{ marginBottom: 0 }}>
              <span className="section-eyebrow">Verified Engineering</span>
              <h2>Built for Transparency &amp; Real-World Accuracy</h2>
              <p>Every prediction is grounded in benchmarked NLP models, semantic evidence, and role-based human oversight.</p>
            </div>
            <div className="arch-grid">
              <div className="arch-card">
                <h4><CpuIcon size={18} /> Tokenization &amp; Sequential NLP</h4>
                <p>Benchmarks word vs. WordPiece tokenization alongside TF-IDF, a 2-layer PyTorch BiLSTM, and fine-tuned DistilBERT on real municipal data.</p>
              </div>
              <div className="arch-card">
                <h4><LayersIcon size={18} /> Multilingual FAISS-RAG Safety Net</h4>
                <p>When classifier confidence drops or text arrives in French or Arabic, dense semantic neighbors supply a grounded category vote and hotspot count.</p>
              </div>
              <div className="arch-card">
                <h4><ShieldCheckIcon size={18} /> Enterprise-Grade Access Control</h4>
                <p>Passwords hashed with bcrypt, stateless HS256 JWT sessions, sentinel route middleware, and isolated Citizen vs. Admin workspaces.</p>
              </div>
            </div>
          </div>
        </section>

        <footer className="landing-footer">
          <div className="footer-inner">
            <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
              <div className="brand-mark" style={{ width: 26, height: 26, borderRadius: 7 }}><LogoIcon size={15} /></div>
              <strong style={{ color: '#fff', fontFamily: 'var(--font-display)' }}>CiviTrack</strong>
              <span>· Intelligent Citizen Complaint Routing</span>
            </div>
            <span>DistilBERT · BiLSTM · Multilingual FAISS · Groq LLM · FastAPI · React</span>
          </div>
        </footer>

        {authOpen && (
          <div className="modal-backdrop" onClick={() => setAuthOpen(false)}>
            <div className="auth-card" onClick={(e) => e.stopPropagation()}>
              <div className="modal-head">
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <div className="brand-mark" style={{ width: 32, height: 32, borderRadius: 9 }}><LogoIcon size={18} /></div>
                  <strong style={{ fontFamily: 'var(--font-display)', fontSize: '1.1rem' }}>CiviTrack Access</strong>
                </div>
                <button className="close-btn" onClick={() => setAuthOpen(false)} aria-label="Close"><CloseIcon size={16} /></button>
              </div>
              <p className="auth-sub">
                {authMode === 'login'
                  ? 'Sign in with your Citizen or Municipal Admin account.'
                  : 'Create a free citizen account to report and track issues.'}
              </p>

              <div className="auth-switch">
                <button
                  type="button"
                  className={authMode === 'login' ? 'active' : ''}
                  onClick={() => { setAuthMode('login'); setAuthError('') }}
                >
                  Sign In
                </button>
                <button
                  type="button"
                  className={authMode === 'register' ? 'active' : ''}
                  onClick={() => { setAuthMode('register'); setAuthError('') }}
                >
                  Create Account
                </button>
              </div>

              {authError && <div className="error">{authError}</div>}

              <form onSubmit={handleAuthSubmit}>
                {authMode === 'register' && (
                  <div className="form-group">
                    <label>Full Name</label>
                    <input
                      type="text"
                      required
                      value={authName}
                      onChange={(e) => setAuthName(e.target.value)}
                      placeholder="Your full name"
                    />
                  </div>
                )}
                <div className="form-group">
                  <label>Email Address</label>
                  <input
                    type="email"
                    required
                    value={authEmail}
                    onChange={(e) => setAuthEmail(e.target.value)}
                    placeholder="name@city.gov"
                  />
                </div>
                <div className="form-group">
                  <label>Password</label>
                  <input
                    type="password"
                    required
                    minLength={6}
                    value={authPassword}
                    onChange={(e) => setAuthPassword(e.target.value)}
                    placeholder="Minimum 6 characters"
                  />
                </div>
                <button className="btn-teal full" type="submit" disabled={authSubmitting}>
                  {authSubmitting ? <><span className="spinner" /> Authenticating…</> : authMode === 'login' ? 'Sign In to CiviTrack' : 'Create Citizen Account'}
                </button>
              </form>

              <div className="auth-security-note">
                <LockIcon size={12} />
                Protected with bcrypt hashing &amp; signed JWT authentication
              </div>
            </div>
          </div>
        )}

        {toast && (
          <div className={`toast ${toast.kind}`}>
            {toast.kind === 'error' ? <AlertIcon size={16} /> : <CheckCircleIcon size={16} />}
            {toast.message}
          </div>
        )}
      </div>
    )
  }

  /* ===================== AUTHENTICATED WORKSPACE ===================== */
  const pageMeta = {
    submit: {
      title: isStaff ? 'Analyze Complaint' : 'Submit a Complaint',
      subtitle: 'Automatic EN / FR / AR detection, classification, urgency scoring & routing',
    },
    dashboard: {
      title: isStaff ? 'Municipal Triage Queue' : 'My Submitted Complaints',
      subtitle: isStaff
        ? 'Review AI-assisted priorities, filter hotspots, and update resolution statuses'
        : 'Track the real-time resolution progress of every issue you have reported',
    },
    analytics: {
      title: 'Analytics & Model Benchmarks',
      subtitle: 'Live operational distribution and offline NLP evaluation metrics',
    },
  }[tab]

  return (
    <div className="app-shell">
      <div className={`sidebar-scrim ${mobileNavOpen ? 'open' : ''}`} onClick={() => setMobileNavOpen(false)} />

      <aside className={`sidebar ${mobileNavOpen ? 'open' : ''}`}>
        <div className="sidebar-head">
          <div className="brand">
            <div className="brand-mark"><LogoIcon size={19} /></div>
            <div>
              <div className="brand-name">CiviTrack</div>
              <div className="brand-sub">{isStaff ? 'Operations Console' : 'Citizen Portal'}</div>
            </div>
          </div>
          <button className="sidebar-close" onClick={() => setMobileNavOpen(false)} aria-label="Close navigation">
            <CloseIcon size={16} />
          </button>
        </div>

        <div className="sidebar-section">
          <div className="sidebar-label">Workspace</div>
          {isStaff && (
            <button className={`nav-item ${tab === 'dashboard' ? 'active' : ''}`} onClick={() => goTab('dashboard')}>
              <span className="nav-item-left"><InboxIcon size={17} /> Triage Queue</span>
              {stats.urgent > 0 ? (
                <span className="nav-count alert">{stats.urgent}</span>
              ) : (
                <span className="nav-count">{stats.total}</span>
              )}
            </button>
          )}
          <button className={`nav-item ${tab === 'submit' ? 'active' : ''}`} onClick={() => goTab('submit')}>
            <span className="nav-item-left"><SendIcon size={17} /> {isStaff ? 'Analyze Complaint' : 'Submit Complaint'}</span>
          </button>
          {!isStaff && (
            <button className={`nav-item ${tab === 'dashboard' ? 'active' : ''}`} onClick={() => goTab('dashboard')}>
              <span className="nav-item-left"><InboxIcon size={17} /> My Complaints</span>
              <span className="nav-count">{stats.total}</span>
            </button>
          )}
          {isStaff && (
            <button className={`nav-item ${tab === 'analytics' ? 'active' : ''}`} onClick={() => goTab('analytics')}>
              <span className="nav-item-left"><ChartIcon size={17} /> Analytics &amp; Benchmarks</span>
            </button>
          )}
        </div>

        {isStaff && (
          <div className="sidebar-section">
            <div className="sidebar-label">NLP Engine Status</div>
            <div className="engine-panel">
              <div className="engine-row">
                <span>Classifier</span>
                <span className={`status-dot ${health?.classifier ? '' : 'off'}`}>
                  {health?.classifier ?? 'offline'}
                </span>
              </div>
              <div className="engine-row">
                <span>FAISS Index</span>
                <span className={`status-dot ${health?.faiss_enabled ? '' : 'off'}`}>
                  {health?.faiss_enabled ? 'ready' : 'off'}
                </span>
              </div>
              <div className="engine-row">
                <span>Groq LLM</span>
                <span className={`status-dot ${health?.groq_enabled ? '' : 'off'}`}>
                  {health?.groq_enabled ? 'active' : 'fallback'}
                </span>
              </div>
            </div>
          </div>
        )}

        <div className="sidebar-footer">
          <div className="profile-card">
            <div className="avatar">{initials(user.full_name)}</div>
            <div className="profile-info">
              <div className="profile-name">{user.full_name}</div>
              <span className="profile-role">{user.role}</span>
            </div>
          </div>
          <button className="btn-logout-sidebar" onClick={handleLogout}>
            <LogoutIcon size={15} />
            Sign Out
          </button>
        </div>
      </aside>

      <div className="app-main">
        <header className="app-topbar">
          <div className="topbar-left">
            <button className="mobile-menu-btn" onClick={() => setMobileNavOpen(true)} aria-label="Open menu">
              <MenuIcon size={19} />
            </button>
            <div>
              <h1 className="page-title">{pageMeta.title}</h1>
              <p className="page-subtitle">{pageMeta.subtitle}</p>
            </div>
          </div>
          <div className="topbar-actions">
            <button
              className="theme-toggle"
              onClick={toggleTheme}
              aria-label="Toggle light or dark mode"
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            >
              {theme === 'dark' ? <SunIcon size={17} /> : <MoonIcon size={17} />}
            </button>
            {tab === 'dashboard' && (
              <button className="btn-secondary" onClick={() => loadComplaints(true)} disabled={refreshing}>
                <RefreshIcon size={15} className={refreshing ? 'spin' : ''} />
                Refresh
              </button>
            )}
            {tab !== 'submit' && (
              <button className="btn-teal sm" onClick={() => goTab('submit')}>
                <PlusIcon size={15} />
                New Complaint
              </button>
            )}
          </div>
        </header>

        <main className="workspace-body">
          {/* Executive KPI Row */}
          <section className="kpi-grid fade-up">
            <div className="kpi-card">
              <div>
                <div className="kpi-lbl">{isStaff ? 'Total Queue' : 'Total Submitted'}</div>
                <div className="kpi-num">{stats.total}</div>
                <div className="kpi-sub">All recorded reports</div>
              </div>
              <div className="kpi-icon navy"><InboxIcon size={20} /></div>
            </div>
            <div className="kpi-card">
              <div>
                <div className="kpi-lbl">{isStaff ? 'Open Urgent' : 'Active Cases'}</div>
                <div className="kpi-num">{isStaff ? stats.urgent : stats.active}</div>
                <div className="kpi-sub">{isStaff ? 'High & Critical unresolved' : 'Currently being handled'}</div>
              </div>
              <div className={`kpi-icon ${isStaff ? 'red' : 'amber'}`}>
                {isStaff ? <AlertIcon size={20} /> : <ClockIcon size={20} />}
              </div>
            </div>
            <div className="kpi-card">
              <div>
                <div className="kpi-lbl">Resolved</div>
                <div className="kpi-num">{stats.resolved}</div>
                <div className="kpi-sub">Completed municipal cases</div>
              </div>
              <div className="kpi-icon teal"><CheckCircleIcon size={20} /></div>
            </div>
            <div className="kpi-card">
              <div>
                <div className="kpi-lbl">Resolution Rate</div>
                <div className="kpi-num">{stats.rate}%</div>
                <div className="kpi-sub">{stats.resolved} of {stats.total || 0} closed</div>
              </div>
              <div className="kpi-icon teal"><ChartIcon size={20} /></div>
            </div>
          </section>

          {/* ---------------- ANALYZE / SUBMIT TAB ---------------- */}
          {tab === 'submit' && (
            <div className="analyze-grid fade-up">
              <section className="card" style={{ marginBottom: 0 }}>
                <div className="card-header">
                  <h2>Describe the Issue</h2>
                  <span className="meta-chip"><GlobeIcon size={12} /> EN · FR · AR</span>
                </div>
                <form onSubmit={handleAnalyze}>
                  <textarea
                    dir="auto"
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    placeholder="Describe the problem, street or landmark, and how long it has persisted…"
                  />
                  <div className="composer-meta">
                    <span>Include location &amp; duration for higher accuracy</span>
                    <span className="mono">{text.length} / 2000</span>
                  </div>

                  <div className="examples">
                    {EXAMPLES.map((ex) => (
                      <button type="button" key={ex.label} className="chip" onClick={() => setText(ex.text)}>
                        <span className="chip-lang">{ex.lang}</span>
                        {ex.label}
                      </button>
                    ))}
                  </div>

                  <button className="btn-teal full" type="submit" disabled={loading || !text.trim()}>
                    {loading ? (
                      <><span className="spinner" /> Analyzing with CiviTrack NLP…</>
                    ) : (
                      <><SparklesIcon size={16} /> Analyze &amp; Route Complaint</>
                    )}
                  </button>
                </form>
              </section>

              <div>
                {loading ? (
                  <section className="card" style={{ marginBottom: 0 }}>
                    <div className="card-header"><h2>Running Hybrid Pipeline…</h2></div>
                    <div className="skeleton-line" style={{ width: '48%', height: 22 }} />
                    <div className="skeleton-line" style={{ width: '100%', height: 54 }} />
                    <div className="skeleton-line" style={{ width: '82%', height: 54 }} />
                    <div className="skeleton-line" style={{ width: '64%', height: 36 }} />
                  </section>
                ) : !result ? (
                  <div className="result-empty">
                    <div className="result-empty-icon"><SparklesIcon size={24} /></div>
                    <h3>Ready for live triage</h3>
                    <p>Submit a complaint on the left to preview predicted category, urgency rationale, extracted location, and similar historical reports.</p>
                  </div>
                ) : (
                  <section className="card fade-up" style={{ marginBottom: 0 }}>
                    <div className="card-header">
                      <h2>Triage Result <span className="mono muted">#{result.id}</span></h2>
                      <div style={{ display: 'flex', gap: 8 }}>
                        <span className={`badge ${result.priority_level}`}>
                          <AlertIcon size={12} />
                          {result.priority_level}
                        </span>
                        <span className={`badge ${STATUS_CLASS[result.status] || 'status-New'}`}>{result.status}</span>
                      </div>
                    </div>

                    <div className="grid-2">
                      <div className="field">
                        <div className="label"><TagIcon size={12} /> Predicted Category</div>
                        <div className="value">{result.complaint_category}</div>
                        <div className="sub">{result.category_source} · {(result.category_confidence * 100).toFixed(1)}% conf</div>
                        <div className="conf-bar"><span style={{ width: `${Math.max(8, result.category_confidence * 100)}%` }} /></div>
                      </div>
                      <div className="field">
                        <div className="label"><BuildingIcon size={12} /> Recommended Dept.</div>
                        <div className="value">{result.responsible_department}</div>
                        <div className="sub">Detected language: <strong>{result.language.toUpperCase()}</strong></div>
                      </div>
                      <div className="field">
                        <div className="label"><MapPinIcon size={12} /> Extracted Location</div>
                        <div className="value">{result.location || 'Not mentioned'}</div>
                        {result.location_missing ? (
                          <div style={{ marginTop: 6 }}>
                            <span className="badge Medium">
                              <AlertIcon size={11} />
                              Location needed for {result.complaint_category}
                            </span>
                          </div>
                        ) : (
                          <div className="sub">{result.location ? 'Auto-extracted from text' : 'Location optional'}</div>
                        )}
                      </div>
                      <div className="field">
                        <div className="label"><CopyCheckIcon size={12} /> Similar Complaints</div>
                        <div className="value tabular">{result.similar_complaints.count} related</div>
                        <div className="sub">Multilingual cosine ≥ 50%</div>
                      </div>
                    </div>

                    <div className="field" style={{ marginTop: 12 }}>
                      <div className="label"><AlertIcon size={12} /> Priority Rationale</div>
                      <div className="sub" style={{ marginTop: 2, color: 'var(--ink-2)' }}>{result.priority_reason}</div>
                    </div>

                    <div className="action-callout">
                      <CheckCircleIcon size={18} />
                      <div>
                        <div className="ac-lbl">Suggested Action</div>
                        <strong>{result.suggested_action}</strong>
                      </div>
                    </div>

                    {isStaff && result.similar_complaints.top_matches?.length > 0 && (
                      <>
                        <div className="label" style={{ marginTop: 20, fontSize: '0.72rem', fontWeight: 700, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                          Top Historical Matches (FAISS)
                        </div>
                        <ul className="matches">
                          {result.similar_complaints.top_matches.map((m, i) => (
                            <li key={i}>
                              <div>
                                <strong>{m.category}</strong> — {m.text}
                                {m.location ? <span className="muted"> · {m.location}</span> : null}
                              </div>
                              <span className="score-pill">{(m.score * 100).toFixed(1)}%</span>
                            </li>
                          ))}
                        </ul>
                      </>
                    )}
                  </section>
                )}
              </div>
            </div>
          )}

          {/* ---------------- DASHBOARD / MY COMPLAINTS TAB ---------------- */}
          {tab === 'dashboard' && (
            <section className="card fade-up">
              <div className="card-header">
                <h2>{isStaff ? 'Active Complaint Records' : 'Your Reported Issues'}</h2>
                <span className="muted tabular">{complaints.length} shown of {allComplaints.length}</span>
              </div>

              <div className="toolbar">
                <div className="search-wrap">
                  <SearchIcon size={16} />
                  <input
                    type="text"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Search text, street, or category…"
                  />
                </div>
                <select value={filterPriority} onChange={(e) => setFilterPriority(e.target.value)}>
                  <option value="">All priorities</option>
                  {PRIORITIES.map((p) => <option key={p} value={p}>{p}</option>)}
                </select>
                <select value={filterStatus} onChange={(e) => setFilterStatus(e.target.value)}>
                  <option value="">All statuses</option>
                  {STATUSES.map((s) => <option key={s} value={s}>{s}</option>)}
                </select>
                <select value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
                  <option value="priority">Sort: Highest priority</option>
                  <option value="newest">Sort: Newest first</option>
                </select>
                {hasFilters && (
                  <button className="btn-secondary" onClick={resetFilters}>Clear</button>
                )}
              </div>

              {complaints.length === 0 ? (
                <div className="empty-state">
                  <div className="result-empty-icon" style={{ margin: '0 auto 12px' }}><InboxIcon size={24} /></div>
                  <h3>{hasFilters ? 'No matching complaints' : 'No complaints submitted yet'}</h3>
                  <p>{hasFilters ? 'Try clearing your search or filter selections.' : 'Submit your first citizen complaint to see it routed here.'}</p>
                  {hasFilters ? (
                    <button className="btn-secondary" onClick={resetFilters}>Reset Filters</button>
                  ) : (
                    <button className="btn-teal sm" onClick={() => goTab('submit')}><PlusIcon size={15} /> Submit Complaint</button>
                  )}
                </div>
              ) : !isStaff ? (
                <div className="citizen-list">
                  {complaints.map((c) => {
                    const stageIdx = Math.max(0, STATUSES.indexOf(c.status))
                    return (
                      <div className="citizen-card" key={c.id}>
                        <div className="citizen-card-top">
                          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                            <strong className="mono" style={{ fontSize: '0.84rem' }}>#{c.id}</strong>
                            <span className={`badge ${c.priority_level}`}>{c.priority_level}</span>
                            <span className={`badge ${STATUS_CLASS[c.status] || 'status-New'}`}>{c.status}</span>
                          </div>
                          <button className="link-btn" onClick={() => setSelectedComplaint(c)}>
                            View Details <ArrowRightIcon size={13} style={{ verticalAlign: 'middle' }} />
                          </button>
                        </div>
                        <p className="citizen-card-text" dir="auto">{c.input_text}</p>
                        <div className="citizen-meta">
                          <span><TagIcon size={13} /> {c.complaint_category}</span>
                          <span><BuildingIcon size={13} /> {c.responsible_department}</span>
                          {c.location ? <span><MapPinIcon size={13} /> {c.location}</span> : null}
                          <span><CopyCheckIcon size={13} /> {c.similar_complaints?.count ?? 0} related</span>
                          {c.created_at ? <span><ClockIcon size={13} /> {formatDate(c.created_at)}</span> : null}
                        </div>
                        <div className="stepper">
                          {STATUSES.map((s, idx) => (
                            <div
                              key={s}
                              className={`step-col ${idx < stageIdx ? 'done' : idx === stageIdx ? 'current' : ''}`}
                            >
                              <div className="step-bar" />
                              <span className="step-lbl">{s}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )
                  })}
                </div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Complaint</th>
                        <th>Category</th>
                        <th>Priority</th>
                        <th>Similar</th>
                        <th>Status</th>
                        <th>Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {complaints.map((c) => (
                        <tr key={c.id} className={`prio-${c.priority_level}`}>
                          <td><strong className="mono">#{c.id}</strong></td>
                          <td className="complaint-cell" dir="auto">
                            <div className="complaint-snippet">{c.input_text}</div>
                            <div className="complaint-sub">
                              <span>{c.submitted_by}</span>
                              {c.location ? <span><MapPinIcon size={11} /> {c.location}</span> : null}
                              {c.created_at ? <span>{formatDate(c.created_at)}</span> : null}
                            </div>
                          </td>
                          <td>
                            <div style={{ fontWeight: 600 }}>{c.complaint_category}</div>
                            <div className="muted" style={{ fontSize: '0.73rem' }}>{c.language.toUpperCase()}</div>
                          </td>
                          <td>
                            <select
                              className="select-compact"
                              value={c.priority_level}
                              onChange={(e) => updateComplaint(c.id, { priority_level: e.target.value })}
                            >
                              {PRIORITIES.map((p) => <option key={p} value={p}>{p}</option>)}
                            </select>
                          </td>
                          <td className="tabular">
                            <span className="score-pill">{c.similar_complaints?.count ?? 0}</span>
                          </td>
                          <td>
                            <select
                              className="select-compact"
                              value={c.status}
                              onChange={(e) => updateComplaint(c.id, { status: e.target.value })}
                            >
                              {STATUSES.map((s) => <option key={s} value={s}>{s}</option>)}
                            </select>
                          </td>
                          <td>
                            <div className="row-actions">
                              {c.status !== 'Resolved' && (
                                <button className="btn-resolve" onClick={() => updateComplaint(c.id, { status: 'Resolved' })}>
                                  <CheckCircleIcon size={13} /> Resolve
                                </button>
                              )}
                              <button className="link-btn" onClick={() => setSelectedComplaint(c)}>Inspect</button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}

          {/* ---------------- ANALYTICS TAB (ADMIN) ---------------- */}
          {tab === 'analytics' && isStaff && analytics && (
            <div className="fade-up">
              <div className="grid-2" style={{ marginBottom: 20 }}>
                <section className="card" style={{ marginBottom: 0 }}>
                  <div className="card-header">
                    <h2>Distribution by Category</h2>
                    <span className="muted tabular">{Object.keys(analytics.by_category).length} active</span>
                  </div>
                  {Object.entries(analytics.by_category).length === 0 ? (
                    <p className="muted">Submit complaints to populate category breakdown.</p>
                  ) : (
                    Object.entries(analytics.by_category).map(([cat, count]) => (
                      <div className="bar-row" key={cat}>
                        <div className="bar-head"><span>{cat}</span><strong className="tabular">{count}</strong></div>
                        <div className="bar-track">
                          <div className="bar-fill" style={{ width: `${(count / Math.max(analytics.total_complaints, 1)) * 100}%` }} />
                        </div>
                      </div>
                    ))
                  )}
                </section>

                <section className="card" style={{ marginBottom: 0 }}>
                  <div className="card-header">
                    <h2>Distribution by Priority</h2>
                    <span className="muted tabular">{analytics.total_complaints} total</span>
                  </div>
                  {Object.entries(analytics.by_priority).map(([lvl, count]) => (
                    <div className="bar-row" key={lvl}>
                      <div className="bar-head">
                        <span><span className={`badge ${lvl}`}>{lvl}</span></span>
                        <strong className="tabular">{count}</strong>
                      </div>
                      <div className="bar-track">
                        <div className={`bar-fill ${lvl}`} style={{ width: `${(count / Math.max(analytics.total_complaints, 1)) * 100}%` }} />
                      </div>
                    </div>
                  ))}
                  {Object.keys(analytics.by_language || {}).length > 0 && (
                    <div style={{ marginTop: 22, paddingTop: 16, borderTop: '1px solid var(--border)' }}>
                      <div className="muted" style={{ fontWeight: 700, fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 10 }}>
                        Languages Detected
                      </div>
                      <div className="lang-pills">
                        {Object.entries(analytics.by_language).map(([lang, count]) => (
                          <div className="lang-pill" key={lang}>
                            <code>{lang}</code>
                            <strong className="tabular">{count}</strong>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </section>
              </div>

              {analytics.model_evaluation?.nyc311_test_comparison?.length > 0 && (
                <section className="card">
                  <div className="card-header">
                    <h2>Offline NLP Model Benchmarks</h2>
                    <span className="stage-tag">NYC 311 · 24,000 real complaints</span>
                  </div>
                  {analytics.model_evaluation.template_overlap && (
                    <div className="insight-banner">
                      <AlertIcon size={17} style={{ flexShrink: 0, marginTop: 1 }} />
                      <div>
                        <strong>Template Overlap Diagnostic:</strong>{' '}
                        {analytics.model_evaluation.template_overlap.test_exact_overlap_pct}% of test records share exact template wording with training data — pair Macro-F1 with the unseen free-text benchmark below.
                      </div>
                    </div>
                  )}
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th>Method Family</th>
                          <th>Train Time</th>
                          <th>Test Macro-F1</th>
                          <th>Unseen Free-Text Acc</th>
                        </tr>
                      </thead>
                      <tbody>
                        {analytics.model_evaluation.nyc311_test_comparison.map((m) => {
                          const ft = analytics.model_evaluation.free_text_generalization?.[m.model]
                          return (
                            <tr key={m.model}>
                              <td><strong>{m.model}</strong></td>
                              <td className="muted">{m.family}</td>
                              <td className="mono tabular">{m.train_seconds}s</td>
                              <td className="mono tabular"><strong>{m.test_macro_f1}</strong></td>
                              <td className="mono tabular">
                                {ft !== undefined ? <span className="score-pill">{(ft * 100).toFixed(1)}%</span> : '—'}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </div>
          )}
        </main>
      </div>

      {/* ---------------- SLIDE-OVER DETAIL DRAWER ---------------- */}
      {selectedComplaint && (
        <div className="drawer-backdrop" onClick={() => setSelectedComplaint(null)}>
          <div className="drawer" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-head">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <h2 style={{ margin: 0, fontSize: '1.1rem' }}>Complaint <span className="mono">#{selectedComplaint.id}</span></h2>
                <span className={`badge ${selectedComplaint.priority_level}`}>{selectedComplaint.priority_level}</span>
              </div>
              <button className="close-btn" onClick={() => setSelectedComplaint(null)} aria-label="Close"><CloseIcon size={16} /></button>
            </div>
            <div className="drawer-body">
              <div className="example-quote" dir="auto" style={{ fontStyle: 'normal', fontWeight: 500 }}>
                {selectedComplaint.input_text}
              </div>
              <div className="muted" style={{ marginBottom: 18 }}>
                Submitted by <strong>{selectedComplaint.submitted_by}</strong>
                {selectedComplaint.created_at ? ` · ${formatDate(selectedComplaint.created_at)}` : ''}
                {` · Language: ${selectedComplaint.language.toUpperCase()}`}
              </div>

              <div className="grid-2" style={{ marginBottom: 14 }}>
                <div className="field">
                  <div className="label"><TagIcon size={12} /> Category</div>
                  <div className="value">{selectedComplaint.complaint_category}</div>
                  {isStaff && (
                    <div className="sub">
                      {selectedComplaint.category_source} · {(selectedComplaint.category_confidence * 100).toFixed(1)}%
                    </div>
                  )}
                </div>
                <div className="field">
                  <div className="label"><BuildingIcon size={12} /> Department</div>
                  <div className="value">{selectedComplaint.responsible_department}</div>
                </div>
                <div className="field">
                  <div className="label"><MapPinIcon size={12} /> Location</div>
                  <div className="value">{selectedComplaint.location || 'Not mentioned'}</div>
                  {selectedComplaint.location_missing && (
                    <div style={{ marginTop: 6 }}>
                      <span className="badge Medium">
                        <AlertIcon size={11} />
                        Location needed
                      </span>
                    </div>
                  )}
                </div>
                <div className="field">
                  <div className="label"><CopyCheckIcon size={12} /> Related Reports</div>
                  <div className="value tabular">{selectedComplaint.similar_complaints?.count ?? 0}</div>
                </div>
              </div>

              <div className="field" style={{ marginBottom: 14 }}>
                <div className="label"><AlertIcon size={12} /> Priority Rationale</div>
                <div className="sub" style={{ color: 'var(--ink-2)', fontSize: '0.86rem' }}>{selectedComplaint.priority_reason}</div>
              </div>

              <div className="action-callout" style={{ marginTop: 0, marginBottom: 20 }}>
                <CheckCircleIcon size={18} />
                <div>
                  <div className="ac-lbl">Suggested Action</div>
                  <strong>{selectedComplaint.suggested_action}</strong>
                </div>
              </div>

              {selectedComplaint.similar_complaints?.top_matches?.length > 0 && (
                <>
                  <div style={{ fontSize: '0.74rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--muted)', marginBottom: 8 }}>
                    Similar Historical Complaints (FAISS)
                  </div>
                  <ul className="matches">
                    {selectedComplaint.similar_complaints.top_matches.map((m, i) => (
                      <li key={i}>
                        <span><strong>{m.category}</strong> — {m.text}</span>
                        <span className="score-pill">{(m.score * 100).toFixed(1)}%</span>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </div>

            {isStaff && (
              <div className="drawer-footer">
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <select
                    className="select-compact"
                    value={selectedComplaint.priority_level}
                    onChange={(e) => updateComplaint(selectedComplaint.id, { priority_level: e.target.value })}
                  >
                    {PRIORITIES.map((p) => <option key={p} value={p}>{p}</option>)}
                  </select>
                  <select
                    className="select-compact"
                    value={selectedComplaint.status}
                    onChange={(e) => updateComplaint(selectedComplaint.id, { status: e.target.value })}
                  >
                    {STATUSES.map((s) => <option key={s} value={s}>{s}</option>)}
                  </select>
                </div>
                {selectedComplaint.status !== 'Resolved' && (
                  <button className="btn-teal sm" onClick={() => updateComplaint(selectedComplaint.id, { status: 'Resolved' })}>
                    <CheckCircleIcon size={15} /> Mark Resolved
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {toast && (
        <div className={`toast ${toast.kind}`}>
          {toast.kind === 'error' ? <AlertIcon size={16} /> : <CheckCircleIcon size={16} />}
          {toast.message}
        </div>
      )}
    </div>
  )
}
