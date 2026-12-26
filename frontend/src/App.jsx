import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertIcon,
  ArrowRightIcon,
  BellIcon,
  BuildingIcon,
  CameraIcon,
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
  MapIcon,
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
  TrashIcon,
} from './components/Icons.jsx'

import { TRANSLATIONS } from './i18n.js'
import LocationMapPicker from './components/LocationMapPicker.jsx'
import AdminGeoMap from './components/AdminGeoMap.jsx'

const CATEGORIES = [
  'Public lighting',
  'Roads & sidewalks',
  'Waste & sanitation',
  'Water & plumbing',
  'Noise',
  'Heating & housing',
  'Parking & traffic',
  'Parks & trees',
]

function previewLanguage(txt) {
  if (!txt || !txt.trim()) return '—'
  if (/[\u0600-\u06FF]/.test(txt)) return 'AR'
  const low = txt.toLowerCase()
  const words = new Set(low.match(/[a-z0-9à-ÿ]+/g) || [])
  const darja = [
    'jemaa', 'jma3a', 'famech', 'mafamech', 'dhaw', 'dhwaw', 'aaychekom', '3aychek',
    'al9awou', 'dharouri', 'tsall7ouh', 'mochkel', 'mochkla', 'ayem', 'barcha', 'barsha',
    'raw', '9bal', '3la', 'yezzi', 'tawwa', 'nheb', 'bech', 'wallah', 'khater', '5ater',
    'sghira', 'kbira', 'mouch', 'mch', 'hedha', 'haka', 'fehmtech', 'yakhi', 'ya5i',
    'wa9tech', 'elwaktech', 'waktech', '7al', 'bled', 'arbi', 'arbii', 'kodem', '9odem',
    'beb', 'gharbi', 'gharbii', 'keka', 'soussa', 'sfax', 'monastir', 'tounes', 'chbik',
    'chnia', 'win', 'brabi', 'famma', 'mte3', 'ta3', 'f', 'fi', 'el',
  ]
  const arabiziHits = (txt.match(/\b[a-zA-Z]+[235789][a-zA-Z0-9]*\b|\b[235789][a-zA-Z]+\b/g) || []).length
  if (darja.filter((w) => words.has(w)).length + arabiziHits >= 2) return 'DARJA'
  const fr = ['le', 'la', 'les', 'des', 'une', 'dans', 'pour', 'pas', 'rue', 'depuis', 'près', 'avec', 'éclairage']
  if (fr.filter((w) => words.has(w)).length >= 2) return 'FR'
  return 'EN'
}

const THEME_KEY = 'civitrack_theme'
const LANG_KEY = 'civitrack_lang'

const EXAMPLES = [
  {
    lang: 'FR',
    label: 'Sousse · Éclairage public',
    location: 'Avenue Habib Bourguiba, Sousse',
    text: "Il n'y a plus d'éclairage public sur l'Avenue Habib Bourguiba à Sousse depuis 3 jours et c'est dangereux la nuit.",
  },
  {
    lang: 'AR',
    label: 'صفاقس · تسرب مياه',
    location: 'طريق قرمدة، صفاقس',
    text: 'يوجد تسرب كبير للمياه في طريق قرمدة بصفاقس منذ يومين والطريق أصبحت مملوءة بالمياه.',
  },
  {
    lang: 'DARJA',
    label: 'القلعة الصغرى · ضوء وماء',
    location: 'Kalaa Sghira, Sousse',
    text: 'ya jemaa raw ma famech dhwaw w la eau f kalaa sghira soussa men 4 ayem aaychekom al9awou solution.',
  },
  {
    lang: 'EN',
    label: 'Tunis · Pothole',
    location: 'Rue de Marseille, Tunis',
    text: 'A deep pothole opened up on Rue de Marseille in Tunis near the school crosswalk three days ago.',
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
  const [uiLang, setUiLang] = useState(() => {
    const saved = localStorage.getItem(LANG_KEY)
    return saved === 'fr' || saved === 'ar' || saved === 'en' ? saved : 'en'
  })
  const t = TRANSLATIONS[uiLang]
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem(THEME_KEY)
    if (saved === 'light' || saved === 'dark') return saved
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  })
  const toggleTheme = () => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))
  const [user, setUser] = useState(null)
  const [authLoading, setAuthLoading] = useState(true)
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

  // Workspace state (always start empty for both citizen and admin)
  const [tab, setTab] = useState('submit')
  const [text, setText] = useState('')
  const [providedLocation, setProvidedLocation] = useState('')
  const [selectedCategory, setSelectedCategory] = useState('')
  const [latitude, setLatitude] = useState(null)
  const [longitude, setLongitude] = useState(null)
  const [confirmingSubmit, setConfirmingSubmit] = useState(false)
  const [imageFile, setImageFile] = useState(null)
  const [imagePreview, setImagePreview] = useState('')
  const photoInputRef = useRef(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)

  // Notifications
  const [notifications, setNotifications] = useState([])
  const [unreadCount, setUnreadCount] = useState(0)
  const [notifOpen, setNotifOpen] = useState(false)

  // Admin response form inside drawer
  const [staffReply, setStaffReply] = useState('')
  const [resolutionDesc, setResolutionDesc] = useState('')
  const [expectedDate, setExpectedDate] = useState('')
  const [savingMeta, setSavingMeta] = useState(false)

  const [complaints, setComplaints] = useState([])
  const [allComplaints, setAllComplaints] = useState([])
  const [refreshing, setRefreshing] = useState(false)
  const [search, setSearch] = useState('')
  const [filterPriority, setFilterPriority] = useState('')
  const [filterStatus, setFilterStatus] = useState('')
  const [sortBy, setSortBy] = useState('newest')
  const [selectedComplaint, setSelectedComplaint] = useState(null)
  const [confirmDeleteId, setConfirmDeleteId] = useState(null)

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

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    localStorage.setItem(THEME_KEY, theme)
  }, [theme])

  useEffect(() => {
    document.documentElement.setAttribute('dir', uiLang === 'ar' ? 'rtl' : 'ltr')
    document.documentElement.setAttribute('lang', uiLang)
    localStorage.setItem(LANG_KEY, uiLang)
  }, [uiLang])

  const apiFetch = async (url, options = {}) => {
    const resp = await fetch(url, {
      ...options,
      credentials: 'include',
    })
    if (resp.status === 401) {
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
    fetch('/api/auth/me', { credentials: 'include' })
      .then(async (r) => {
        if (!r.ok) throw new Error('unauthorized')
        const u = await r.json()
        setUser(u)
        setTab((prev) => (prev === 'submit' && (u.role === 'admin' || u.role === 'staff') ? 'dashboard' : prev))
      })
      .catch(() => {
        setUser(null)
      })
      .finally(() => setAuthLoading(false))
  }, [])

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

  const loadNotifications = async () => {
    const r = await apiFetch('/api/notifications')
    if (r.ok) {
      const data = await r.json()
      setNotifications(data.items || [])
      setUnreadCount(data.unread_count || 0)
    }
  }

  const markNotifRead = async (notif) => {
    if (!notif.is_read) {
      await apiFetch(`/api/notifications/${notif.id}/read`, { method: 'PATCH' })
      loadNotifications()
    }
    if (notif.complaint_id) {
      const found = allComplaints.find((c) => c.id === notif.complaint_id)
      if (found) setSelectedComplaint(found)
      setNotifOpen(false)
    }
  }

  const markAllRead = async () => {
    await apiFetch('/api/notifications/read-all', { method: 'POST' })
    loadNotifications()
  }

  useEffect(() => {
    if (selectedComplaint) {
      setStaffReply(selectedComplaint.staff_response || '')
      setResolutionDesc(selectedComplaint.resolution_description || '')
      setExpectedDate(selectedComplaint.expected_resolution_date || '')
    }
  }, [selectedComplaint?.id])

  useEffect(() => {
    if (!user) return
    loadComplaints()
    loadNotifications()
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
        credentials: 'include',
        body: JSON.stringify(body),
      })
      const data = await r.json()
      if (!r.ok) {
        setAuthError(data.detail || 'Authentication failed')
        return
      }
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

  const handleLogout = async () => {
    await fetch('/api/auth/logout', { method: 'POST', credentials: 'include' }).catch(() => {})
    setUser(null)
    setText('')
    setProvidedLocation('')
    setSelectedCategory('')
    setLatitude(null)
    setLongitude(null)
    setConfirmingSubmit(false)
    setImageFile(null)
    setImagePreview('')
    if (photoInputRef.current) photoInputRef.current.value = ''
    setResult(null)
    setComplaints([])
    setAllComplaints([])
    setAnalytics(null)
    setSelectedComplaint(null)
    notify('Signed out of CiviTrack')
  }

  const removeSelectedPhoto = () => {
    if (imagePreview) URL.revokeObjectURL(imagePreview)
    setImageFile(null)
    setImagePreview('')
    if (photoInputRef.current) photoInputRef.current.value = ''
  }

  const handleImageChange = (e) => {
    const file = e.target.files?.[0]
    if (!file) {
      setImageFile(null)
      setImagePreview('')
      return
    }
    if (file.size > 5 * 1024 * 1024) {
      notify('Image exceeds 5 MB limit', 'error')
      return
    }
    setImageFile(file)
    setImagePreview(URL.createObjectURL(file))
  }

  const handleRequestConfirm = (e) => {
    e.preventDefault()
    if (!text.trim()) return
    setConfirmingSubmit(true)
  }

  const handleAnalyze = async () => {
    if (!text.trim()) return
    setLoading(true)
    setConfirmingSubmit(false)
    try {
      const formData = new FormData()
      formData.append('text', text)
      if (providedLocation.trim()) formData.append('provided_location', providedLocation.trim())
      if (selectedCategory) formData.append('selected_category', selectedCategory)
      if (latitude != null && longitude != null) {
        formData.append('latitude', String(latitude))
        formData.append('longitude', String(longitude))
      }
      if (imageFile) formData.append('image', imageFile)

      const r = await apiFetch('/api/complaints/submit', {
        method: 'POST',
        body: formData,
      })
      const data = await r.json()
      if (!r.ok) throw new Error(data.detail || `Error ${r.status}`)
      setResult(data)
      setText('')
      setProvidedLocation('')
      removeSelectedPhoto()
      setLatitude(null)
      setLongitude(null)
      setSelectedCategory('')
      loadComplaints()
      loadNotifications()
      notify(`Complaint #${data.id} submitted with AI recommendation`)
    } catch (err) {
      notify(err.message || 'Analysis failed', 'error')
    } finally {
      setLoading(false)
    }
  }

  const handleSaveStaffDetails = async () => {
    if (!selectedComplaint) return
    const patch = {}
    const nextReply = staffReply.trim()
    const nextDesc = resolutionDesc.trim()
    const nextDate = expectedDate.trim()

    if (nextReply !== (selectedComplaint.staff_response || '').trim() && nextReply) {
      patch.staff_response = nextReply
    }
    if (nextDesc !== (selectedComplaint.resolution_description || '').trim() && nextDesc) {
      patch.resolution_description = nextDesc
    }
    if (nextDate !== (selectedComplaint.expected_resolution_date || '').trim() && nextDate) {
      patch.expected_resolution_date = nextDate
    }

    if (Object.keys(patch).length === 0) {
      notify('No new changes to save', 'info')
      return
    }

    setSavingMeta(true)
    try {
      await updateComplaint(selectedComplaint.id, patch)
      loadNotifications()
    } finally {
      setSavingMeta(false)
    }
  }

  const handleUploadAfterPhoto = async (e) => {
    const file = e.target.files?.[0]
    if (!file || !selectedComplaint) return
    const fd = new FormData()
    fd.append('image', file)
    const r = await apiFetch(`/api/complaints/${selectedComplaint.id}/after-photo`, {
      method: 'POST',
      body: fd,
    })
    if (r.ok) {
      const updated = await r.json()
      setSelectedComplaint(updated)
      loadComplaints()
      loadNotifications()
      notify(`After-resolution photo uploaded for #${selectedComplaint.id}`)
    } else {
      notify('Could not upload resolution photo', 'error')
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

  const deleteComplaint = async (id) => {
    const r = await apiFetch(`/api/complaints/${id}`, { method: 'DELETE' })
    setConfirmDeleteId(null)
    if (r.ok) {
      notify(`Deleted complaint #${id}`)
      if (selectedComplaint?.id === id) setSelectedComplaint(null)
      if (result?.id === id) setResult(null)
      loadComplaints()
    } else {
      const data = await r.json().catch(() => ({}))
      notify(data.detail || 'Could not delete complaint', 'error')
    }
  }

  const resetFilters = () => {
    setSearch('')
    setFilterPriority('')
    setFilterStatus('')
    setSortBy('newest')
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
              <a className="nav-link hide-sm" href="#how-it-works">{t.howItWorksNav}</a>
              <a className="nav-link hide-sm" href="#architecture">{t.architectureNav}</a>
              <div className="lang-switch on-dark" role="group" aria-label="Language">
                {['en', 'fr', 'ar'].map((code) => (
                  <button
                    key={code}
                    type="button"
                    className={uiLang === code ? 'active' : ''}
                    onClick={() => setUiLang(code)}
                  >
                    {code.toUpperCase()}
                  </button>
                ))}
              </div>
              <button className="nav-link" onClick={() => openAuth('login')}>{t.signIn}</button>
              <button
                className="theme-toggle on-dark"
                onClick={toggleTheme}
                aria-label="Toggle light or dark mode"
                title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              >
                {theme === 'dark' ? <SunIcon size={17} /> : <MoonIcon size={17} />}
              </button>
              <button className="btn-teal sm" onClick={() => openAuth('register')}>
                {t.getStarted}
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
                {t.heroEyebrow}
              </div>
              <h1 className="hero-title">
                {t.heroTitleStart}
                <span className="accent">{t.heroTitleAccent}</span>
              </h1>
              <p className="hero-desc">{t.heroDesc}</p>
              <div className="hero-ctas">
                <button className="btn-teal lg" onClick={() => openAuth('register')}>
                  {t.submitCta}
                  <ArrowRightIcon size={17} />
                </button>
                <button className="btn-outline-light" onClick={() => openAuth('login')}>
                  <LockIcon size={16} />
                  {t.staffSignIn}
                </button>
              </div>
              <div className="trust-strip">
                <span className="trust-item"><LayersIcon size={15} /> {t.trustBenchmark}</span>
                <span className="trust-item"><GlobeIcon size={15} /> {t.trustLangs}</span>
                <span className="trust-item"><ShieldCheckIcon size={15} /> {t.trustSecurity}</span>
              </div>
            </div>

            <div className="example-card fade-up">
              <div className="example-head">
                <span className="example-eyebrow">
                  <span className="live-dot" />
                  {t.liveExample}
                </span>
                <span className="priority-pill-hero">
                  <AlertIcon size={13} />
                  {t.highPriority}
                </span>
              </div>
              <div className="example-quote">{t.exampleQuote}</div>
              <div className="example-grid">
                <div className="mini-card">
                  <div className="mini-label"><TagIcon size={12} /> {t.predictedCat}</div>
                  <div className="mini-val">Public Lighting</div>
                </div>
                <div className="mini-card teal">
                  <div className="mini-label"><BuildingIcon size={12} /> {t.recommendedDept}</div>
                  <div className="mini-val">Municipal Services</div>
                </div>
              </div>
              <div className="example-meta-row">
                <span className="meta-chip"><MapPinIcon size={12} /> Avenue Habib Bourguiba, Sousse</span>
                <span className="meta-chip"><CopyCheckIcon size={12} /> 12 benchmark matches</span>
              </div>
              <div className="example-action">
                <span className="mini-label"><SparklesIcon size={12} /> {t.suggestedAction}</span>
                <strong>{t.exampleActionText}</strong>
              </div>
              <div className="example-rationale">
                <strong>{t.exampleRationaleLabel}</strong> {t.exampleRationale}
              </div>
            </div>
          </div>
        </section>

        <section className="how-section" id="how-it-works">
          <div className="section-head">
            <span className="section-eyebrow">{t.howEyebrow}</span>
            <h2>{t.howTitle}</h2>
            <p>{t.howSubtitle}</p>
          </div>
          <div className="stages-grid">
            {[
              { num: '01', icon: MessageIcon, title: t.s1Title, desc: t.s1Desc, tag: 'EN · FR · AR · Derja' },
              { num: '02', icon: LayersIcon, title: t.s2Title, desc: t.s2Desc, tag: 'DistilBERT + FAISS-RAG' },
              { num: '03', icon: SparklesIcon, title: t.s3Title, desc: t.s3Desc, tag: 'Rules + Groq LLM' },
              { num: '04', icon: ShieldCheckIcon, title: t.s4Title, desc: t.s4Desc, tag: 'Real Audit Log' },
            ].map((stage) => {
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
      title: isStaff ? t.navAnalyze : t.navSubmit,
      subtitle: t.pageAnalyzeSub,
    },
    dashboard: {
      title: isStaff ? t.navTriageQueue : t.navMyComplaints,
      subtitle: isStaff ? t.pageDashboardSubStaff : t.pageDashboardSubCitizen,
    },
    analytics: {
      title: t.navAnalytics,
      subtitle: t.pageAnalyticsSub,
    },
    map: {
      title: t.navGeoMap,
      subtitle: t.pageGeoMapSub,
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
              <div className="brand-sub">{isStaff ? t.opsConsole : t.citizenPortal}</div>
            </div>
          </div>
          <button className="sidebar-close" onClick={() => setMobileNavOpen(false)} aria-label="Close navigation">
            <CloseIcon size={16} />
          </button>
        </div>

        <div className="sidebar-section">
          <div className="sidebar-label">{t.navWorkspace}</div>
          {isStaff && (
            <button className={`nav-item ${tab === 'dashboard' ? 'active' : ''}`} onClick={() => goTab('dashboard')}>
              <span className="nav-item-left"><InboxIcon size={17} /> {t.navTriageQueue}</span>
              {stats.urgent > 0 ? (
                <span className="nav-count alert">{stats.urgent}</span>
              ) : (
                <span className="nav-count">{stats.total}</span>
              )}
            </button>
          )}
          <button className={`nav-item ${tab === 'submit' ? 'active' : ''}`} onClick={() => goTab('submit')}>
            <span className="nav-item-left"><SendIcon size={17} /> {isStaff ? t.navAnalyze : t.navSubmit}</span>
          </button>
          {!isStaff && (
            <button className={`nav-item ${tab === 'dashboard' ? 'active' : ''}`} onClick={() => goTab('dashboard')}>
              <span className="nav-item-left"><InboxIcon size={17} /> {t.navMyComplaints}</span>
              <span className="nav-count">{stats.total}</span>
            </button>
          )}
          {isStaff && (
            <>
              <button className={`nav-item ${tab === 'map' ? 'active' : ''}`} onClick={() => goTab('map')}>
                <span className="nav-item-left"><MapIcon size={17} /> {t.navGeoMap}</span>
              </button>
              <button className={`nav-item ${tab === 'analytics' ? 'active' : ''}`} onClick={() => goTab('analytics')}>
                <span className="nav-item-left"><ChartIcon size={17} /> {t.navAnalytics}</span>
              </button>
            </>
          )}
        </div>

        {isStaff && (
          <div className="sidebar-section">
            <div className="sidebar-label">{t.engineStatus}</div>
            <div className="engine-panel">
              <div className="engine-row">
                <span>{t.classifierLabel}</span>
                <span className={`status-dot ${health?.classifier ? '' : 'off'}`}>
                  {health?.classifier ?? t.offline}
                </span>
              </div>
              <div className="engine-row">
                <span>{t.faissLabel}</span>
                <span className={`status-dot ${health?.faiss_enabled ? '' : 'off'}`}>
                  {health?.faiss_enabled ? t.ready : t.off}
                </span>
              </div>
              <div className="engine-row">
                <span>{t.groqLabel}</span>
                <span className={`status-dot ${health?.groq_enabled ? '' : 'off'}`}>
                  {health?.groq_enabled ? t.active : t.fallback}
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
              <span className="profile-role">{isStaff ? t.roleAdmin : t.roleCitizen}</span>
            </div>
          </div>
          <button className="btn-logout-sidebar" onClick={handleLogout}>
            <LogoutIcon size={15} />
            {t.signOut}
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
            <div className="notif-wrap">
              <button
                type="button"
                className="notif-btn"
                onClick={() => { setNotifOpen((o) => !o); loadNotifications() }}
                aria-label="Notifications"
                title="Notifications"
              >
                <BellIcon size={17} />
                {unreadCount > 0 && <span className="notif-badge">{unreadCount > 9 ? '9+' : unreadCount}</span>}
              </button>
              {notifOpen && (
                <div className="notif-dropdown">
                  <div className="notif-head">
                    <span>Notifications ({unreadCount})</span>
                    {unreadCount > 0 && (
                      <button type="button" className="link-btn" onClick={markAllRead}>
                        Mark all read
                      </button>
                    )}
                  </div>
                  <div className="notif-list">
                    {notifications.length === 0 ? (
                      <div className="empty-state" style={{ padding: 24 }}>
                        <p className="muted" style={{ margin: 0 }}>No notifications yet.</p>
                      </div>
                    ) : (
                      notifications.map((n) => (
                        <button
                          type="button"
                          key={n.id}
                          className={`notif-item ${n.is_read ? '' : 'unread'}`}
                          onClick={() => markNotifRead(n)}
                        >
                          <div className="notif-item-title">
                            <span>{n.title}</span>
                            {!n.is_read && <span className="notif-dot" />}
                          </div>
                          <div className="notif-item-msg">{n.message}</div>
                          <div className="notif-item-time">{formatDate(n.created_at)}</div>
                        </button>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>
            <div className="lang-switch" role="group" aria-label="Language">
              {['en', 'fr', 'ar'].map((code) => (
                <button
                  key={code}
                  type="button"
                  className={uiLang === code ? 'active' : ''}
                  onClick={() => setUiLang(code)}
                >
                  {code.toUpperCase()}
                </button>
              ))}
            </div>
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
                {t.refresh}
              </button>
            )}
            {tab !== 'submit' && (
              <button className="btn-teal sm" onClick={() => goTab('submit')}>
                <PlusIcon size={15} />
                {t.newComplaint}
              </button>
            )}
          </div>
        </header>

        <main className="workspace-body">
          {/* Executive KPI Row */}
          <section className="kpi-grid fade-up">
            <div className="kpi-card">
              <div>
                <div className="kpi-lbl">{isStaff ? t.kpiTotalQueue : t.kpiTotalSubmitted}</div>
                <div className="kpi-num">{stats.total}</div>
                <div className="kpi-sub">{t.subAllReports}</div>
              </div>
              <div className="kpi-icon navy"><InboxIcon size={20} /></div>
            </div>
            <div className="kpi-card">
              <div>
                <div className="kpi-lbl">{isStaff ? t.kpiOpenUrgent : t.kpiActiveCases}</div>
                <div className="kpi-num">{isStaff ? stats.urgent : stats.active}</div>
                <div className="kpi-sub">{isStaff ? t.subUrgent : t.subHandling}</div>
              </div>
              <div className={`kpi-icon ${isStaff ? 'red' : 'amber'}`}>
                {isStaff ? <AlertIcon size={20} /> : <ClockIcon size={20} />}
              </div>
            </div>
            <div className="kpi-card">
              <div>
                <div className="kpi-lbl">{t.kpiResolved}</div>
                <div className="kpi-num">{stats.resolved}</div>
                <div className="kpi-sub">{t.subCompleted}</div>
              </div>
              <div className="kpi-icon teal"><CheckCircleIcon size={20} /></div>
            </div>
            <div className="kpi-card">
              <div>
                <div className="kpi-lbl">{t.kpiResRate}</div>
                <div className="kpi-num">{stats.rate}%</div>
                <div className="kpi-sub">{t.subClosed(stats.resolved, stats.total || 0)}</div>
              </div>
              <div className="kpi-icon teal"><ChartIcon size={20} /></div>
            </div>
          </section>

          {/* ---------------- ANALYZE / SUBMIT TAB ---------------- */}
          {tab === 'submit' && (
            <div className="analyze-grid fade-up">
              <section className="card" style={{ marginBottom: 0 }}>
                <div className="card-header">
                  <h2>{t.describeIssue}</h2>
                  <span className="meta-chip">
                    <GlobeIcon size={12} /> Detected: <strong>{previewLanguage(text)}</strong>
                  </span>
                </div>
                <form onSubmit={handleRequestConfirm}>
                  <textarea
                    dir="auto"
                    value={text}
                    onChange={(e) => { setText(e.target.value); setConfirmingSubmit(false) }}
                    placeholder="Describe the problem, street or landmark, and how long it has persisted…"
                  />
                  <div className="composer-meta">
                    <span>{t.trustBenchmark}</span>
                    <span className="mono">{text.length} / 2000</span>
                  </div>

                  <div className="grid-2" style={{ marginBottom: 14 }}>
                    <div className="form-group" style={{ marginBottom: 0 }}>
                      <label>{t.locationLabel}</label>
                      <input
                        type="text"
                        dir="auto"
                        value={providedLocation}
                        onChange={(e) => setProvidedLocation(e.target.value)}
                        placeholder={t.locationPlaceholder}
                      />
                    </div>
                    <div className="form-group" style={{ marginBottom: 0 }}>
                      <label>Category (Optional — AI predicts if blank)</label>
                      <select
                        value={selectedCategory}
                        onChange={(e) => setSelectedCategory(e.target.value)}
                      >
                        <option value="">Auto-detect with AI</option>
                        {CATEGORIES.map((cat) => (
                          <option key={cat} value={cat}>{cat}</option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="form-group">
                    <label><MapPinIcon size={13} style={{ verticalAlign: 'middle' }} /> Pick Location on Map (Optional)</label>
                    <LocationMapPicker
                      latitude={latitude}
                      longitude={longitude}
                      onChange={(lat, lng) => { setLatitude(lat); setLongitude(lng) }}
                    />
                  </div>

                  <div className="form-group">
                    <label><CameraIcon size={13} style={{ verticalAlign: 'middle' }} /> {t.photoLabel}</label>
                    <label className="upload-box">
                      <span>{imageFile ? imageFile.name : t.photoHint}</span>
                      <input
                        ref={photoInputRef}
                        type="file"
                        accept="image/png,image/jpeg,image/webp"
                        onChange={handleImageChange}
                        style={{ maxWidth: 210, border: 'none', padding: 0, background: 'transparent' }}
                      />
                    </label>
                    {imagePreview && (
                      <div style={{ position: 'relative', marginTop: 8 }}>
                        <img src={imagePreview} alt="Preview" className="upload-preview" style={{ marginTop: 0 }} />
                        <button
                          type="button"
                          className="btn-delete-confirm"
                          onClick={removeSelectedPhoto}
                          style={{ position: 'absolute', top: 10, right: 10, display: 'inline-flex', alignItems: 'center', gap: 5 }}
                        >
                          <CloseIcon size={13} /> {t.cancel} / Remove
                        </button>
                      </div>
                    )}
                  </div>

                  <div className="examples">
                    {EXAMPLES.map((ex) => (
                      <button
                        type="button"
                        key={ex.label}
                        className="chip"
                        onClick={() => {
                          setText(ex.text)
                          setProvidedLocation(ex.location || '')
                          setConfirmingSubmit(false)
                        }}
                      >
                        <span className="chip-lang">{ex.lang}</span>
                        {ex.label}
                      </button>
                    ))}
                  </div>

                  {!confirmingSubmit ? (
                    <button className="btn-teal full" type="submit" disabled={loading || !text.trim()}>
                      {loading ? (
                        <><span className="spinner" /> {t.analyzing}</>
                      ) : (
                        <><SparklesIcon size={16} /> {t.analyzeBtn}</>
                      )}
                    </button>
                  ) : (
                    <div className="confirm-box fade-up">
                      <h4>Confirm submission before sending</h4>
                      <div className="confirm-meta">
                        <span><strong>Language preview:</strong> {previewLanguage(text)}</span>
                        <span><strong>Location:</strong> {providedLocation.trim() || 'Not specified'}{latitude != null ? ` (${latitude.toFixed(4)}, ${longitude.toFixed(4)})` : ''}</span>
                        <span><strong>Category:</strong> {selectedCategory || 'Auto-detect with AI'}</span>
                        <span><strong>Photo:</strong> {imageFile ? imageFile.name : 'None'}</span>
                      </div>
                      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                        <button type="button" className="btn-teal sm" onClick={handleAnalyze} disabled={loading}>
                          {loading ? <><span className="spinner" /> Sending…</> : 'Confirm & Submit'}
                        </button>
                        <button type="button" className="btn-secondary" onClick={() => setConfirmingSubmit(false)}>
                          Edit
                        </button>
                      </div>
                    </div>
                  )}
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
                    <h3>{t.readyTitle}</h3>
                    <p>{t.readyDesc}</p>
                  </div>
                ) : (
                  <section className="card fade-up" style={{ marginBottom: 0 }}>
                    <div className="card-header">
                      <h2>{t.triageResult} <span className="mono muted">#{result.id}</span></h2>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        <span className={`badge ${result.status === 'New' ? 'ai-pending' : 'staff-confirmed'}`}>
                          {result.status === 'New' ? t.pendingStaff : t.confirmedByStaff}
                        </span>
                        <span className={`badge ${result.priority_level}`}>
                          <AlertIcon size={12} />
                          {result.priority_level}
                        </span>
                      </div>
                    </div>

                    <div className="grid-2">
                      <div className="field">
                        <div className="label"><TagIcon size={12} /> {t.predictedCat}</div>
                        <div className="value">{result.complaint_category}</div>
                        <div className="sub">{result.category_source} · {(result.category_confidence * 100).toFixed(1)}% conf</div>
                        <div className="conf-bar"><span style={{ width: `${Math.max(8, result.category_confidence * 100)}%` }} /></div>
                      </div>
                      <div className="field">
                        <div className="label"><BuildingIcon size={12} /> {t.recommendedDept}</div>
                        <div className="value">{result.responsible_department}</div>
                        <div className="sub">{t.detectedLangLabel} <strong>{result.language.toUpperCase()}</strong></div>
                      </div>
                      <div className="field">
                        <div className="label"><MapPinIcon size={12} /> {t.extractedLocation}</div>
                        <div className="value">{result.location || t.notMentioned}</div>
                        {result.location_missing ? (
                          <div style={{ marginTop: 6 }}>
                            <span className="badge Medium">
                              <AlertIcon size={11} />
                              {t.locationNeeded} {result.complaint_category}
                            </span>
                          </div>
                        ) : (
                          <div className="sub">{result.location ? t.autoExtracted : t.locationOptional}</div>
                        )}
                      </div>
                      <div className="field">
                        <div className="label"><CopyCheckIcon size={12} /> {t.similarComplaints}</div>
                        <div className="value tabular">{t.relatedLabel(result.similar_complaints.count)}</div>
                        <div className="sub">{t.cosineHint}</div>
                      </div>
                    </div>

                    <div className="field" style={{ marginTop: 12 }}>
                      <div className="label"><AlertIcon size={12} /> {t.priorityRationale}</div>
                      <div className="sub" style={{ marginTop: 2, color: 'var(--ink-2)' }}>{result.priority_reason}</div>
                    </div>

                    <div className="action-callout">
                      <CheckCircleIcon size={18} />
                      <div>
                        <div className="ac-lbl">{t.suggestedAction}</div>
                        <strong>{result.suggested_action}</strong>
                      </div>
                    </div>

                    {isStaff && result.similar_complaints.top_matches?.length > 0 && (
                      <>
                        <div className="label" style={{ marginTop: 20, fontSize: '0.72rem', fontWeight: 700, color: 'var(--muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                          {t.topMatches}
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
                <h2>{isStaff ? t.activeRecords : t.yourIssues}</h2>
                <span className="muted tabular">{t.shownOf(complaints.length, allComplaints.length)}</span>
              </div>

              <div className="toolbar">
                <div className="search-wrap">
                  <SearchIcon size={16} />
                  <input
                    type="text"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder={t.searchPlaceholder}
                  />
                </div>
                <select value={filterPriority} onChange={(e) => setFilterPriority(e.target.value)}>
                  <option value="">{t.allPriorities}</option>
                  {PRIORITIES.map((p) => <option key={p} value={p}>{p}</option>)}
                </select>
                <select value={filterStatus} onChange={(e) => setFilterStatus(e.target.value)}>
                  <option value="">{t.allStatuses}</option>
                  {STATUSES.map((s) => <option key={s} value={s}>{s}</option>)}
                </select>
                <select value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
                  <option value="priority">{t.sortPriority}</option>
                  <option value="newest">{t.sortNewest}</option>
                </select>
                {hasFilters && (
                  <button className="btn-secondary" onClick={resetFilters}>{t.clear}</button>
                )}
              </div>

              {complaints.length === 0 ? (
                <div className="empty-state">
                  <div className="result-empty-icon" style={{ margin: '0 auto 12px' }}><InboxIcon size={24} /></div>
                  <h3>{hasFilters ? t.noMatchTitle : t.noComplaintsTitle}</h3>
                  <p>{hasFilters ? t.noMatchDesc : t.noComplaintsDesc}</p>
                  {hasFilters ? (
                    <button className="btn-secondary" onClick={resetFilters}>{t.resetFilters}</button>
                  ) : (
                    <button className="btn-teal sm" onClick={() => goTab('submit')}><PlusIcon size={15} /> {t.navSubmit}</button>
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
                          <div className="row-actions">
                            {c.status === 'New' && (
                              confirmDeleteId === c.id ? (
                                <>
                                  <button
                                    className="btn-delete-confirm"
                                    onClick={() => deleteComplaint(c.id)}
                                  >
                                    Confirm
                                  </button>
                                  <button
                                    className="link-btn"
                                    style={{ color: 'var(--muted)' }}
                                    onClick={() => setConfirmDeleteId(null)}
                                  >
                                    Cancel
                                  </button>
                                </>
                              ) : (
                                <button
                                  className="btn-delete-link"
                                  onClick={() => setConfirmDeleteId(c.id)}
                                  title="Withdraw complaint"
                                >
                                  <TrashIcon size={13} /> Delete
                                </button>
                              )
                            )}
                            <button className="link-btn" onClick={() => setSelectedComplaint(c)}>
                              View Details <ArrowRightIcon size={13} style={{ verticalAlign: 'middle' }} />
                            </button>
                          </div>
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
                        <th>{t.thId}</th>
                        <th>{t.thComplaint}</th>
                        <th>{t.thCategory}</th>
                        <th>{t.thPriority}</th>
                        <th>{t.thSimilar}</th>
                        <th>{t.thStatus}</th>
                        <th>{t.thActions}</th>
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
                            <span className={`badge ${c.priority_level}`}>
                              {c.priority_level}
                            </span>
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

          {/* ---------------- GEOGRAPHIC MAP TAB (ADMIN) ---------------- */}
          {tab === 'map' && isStaff && (
            <AdminGeoMap
              complaints={allComplaints}
              onSelectComplaint={(c) => setSelectedComplaint(c)}
            />
          )}

          {/* ---------------- ANALYTICS TAB (ADMIN) ---------------- */}
          {tab === 'analytics' && isStaff && analytics && (
            <div className="fade-up">
              <div className="grid-2" style={{ marginBottom: 20 }}>
                <section className="card" style={{ marginBottom: 0 }}>
                  <div className="card-header">
                    <h2>{t.distCategory}</h2>
                    <span className="muted tabular">{Object.keys(analytics.by_category).length}</span>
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
                    <h2>{t.distPriority}</h2>
                    <span className="muted tabular">{analytics.total_complaints}</span>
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
                        {t.langsDetected}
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

              <div className="insight-banner" style={{ marginBottom: 16 }}>
                <LayersIcon size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <span>{t.benchmarkNote}</span>
              </div>
              {analytics.model_evaluation?.nyc311_test_comparison?.length > 0 && (
                <section className="card">
                  <div className="card-header">
                    <h2>{t.offlineBenchmarks}</h2>
                    <span className="stage-tag">NYC 311 · 24,000</span>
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
                          <th>{t.colModel}</th>
                          <th>{t.colFamily}</th>
                          <th>{t.colTrain}</th>
                          <th>{t.colF1}</th>
                          <th>{t.colFreeText}</th>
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

              <div className="field" style={{ marginBottom: 14 }}>
                <div className="label"><ClockIcon size={12} /> Tracking Timeline</div>
                <div className="sub" style={{ display: 'grid', gap: 4, color: 'var(--ink-2)', fontSize: '0.82rem' }}>
                  <span><strong>Submitted:</strong> {formatDate(selectedComplaint.created_at) || '—'}</span>
                  <span><strong>Assigned:</strong> {selectedComplaint.assigned_at ? formatDate(selectedComplaint.assigned_at) : 'Not assigned yet'}</span>
                  <span><strong>Last update:</strong> {formatDate(selectedComplaint.updated_at || selectedComplaint.created_at) || '—'}</span>
                  <span><strong>Expected resolution:</strong> {selectedComplaint.expected_resolution_date || 'Not scheduled yet'}</span>
                  {selectedComplaint.latitude != null && selectedComplaint.longitude != null && (
                    <span><strong>Map pin:</strong> {Number(selectedComplaint.latitude).toFixed(5)}, {Number(selectedComplaint.longitude).toFixed(5)}</span>
                  )}
                </div>
              </div>

              {selectedComplaint.staff_response && (
                <div className="staff-reply-box">
                  <div className="sr-lbl">Municipal Staff Response</div>
                  <div>{selectedComplaint.staff_response}</div>
                </div>
              )}

              {selectedComplaint.resolution_description && (
                <div className="action-callout" style={{ marginTop: 0, marginBottom: 14 }}>
                  <CheckCircleIcon size={18} />
                  <div>
                    <div className="ac-lbl">Resolution Description</div>
                    <strong>{selectedComplaint.resolution_description}</strong>
                  </div>
                </div>
              )}

              {(selectedComplaint.image_url || selectedComplaint.after_image_url) && (
                <div className="before-after-grid">
                  {selectedComplaint.image_url && (
                    <div className="ba-card">
                      <span>Before (Citizen Photo)</span>
                      <img src={selectedComplaint.image_url} alt="Before" />
                    </div>
                  )}
                  {selectedComplaint.after_image_url && (
                    <div className="ba-card">
                      <span>After (Resolution Photo)</span>
                      <img src={selectedComplaint.after_image_url} alt="After" />
                    </div>
                  )}
                </div>
              )}

              {isStaff && (
                <div className="admin-response-form">
                  <strong style={{ fontSize: '0.86rem' }}>Staff Response &amp; Resolution Update</strong>
                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label>Expected Resolution Date</label>
                    <input
                      type="date"
                      value={expectedDate}
                      onChange={(e) => setExpectedDate(e.target.value)}
                    />
                  </div>
                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label>Municipal Staff Response</label>
                    <textarea
                      value={staffReply}
                      onChange={(e) => setStaffReply(e.target.value)}
                      placeholder="Write a response visible to the citizen…"
                    />
                  </div>
                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label>Resolution Description</label>
                    <textarea
                      value={resolutionDesc}
                      onChange={(e) => setResolutionDesc(e.target.value)}
                      placeholder="Describe the repair or work completed…"
                    />
                  </div>
                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label>Upload After-Resolution Photo</label>
                    <input
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      onChange={handleUploadAfterPhoto}
                    />
                  </div>
                  <button
                    type="button"
                    className="btn-teal sm"
                    onClick={handleSaveStaffDetails}
                    disabled={savingMeta}
                  >
                    {savingMeta ? 'Saving…' : 'Save Update & Notify Citizen'}
                  </button>
                </div>
              )}

              <div style={{ fontSize: '0.74rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--muted)', margin: '20px 0 6px' }}>
                {t.auditHistory}
              </div>
              {selectedComplaint.audit_log?.length > 0 ? (
                <ul className="audit-timeline">
                  {selectedComplaint.audit_log.map((log) => (
                    <li className="audit-item" key={log.id}>
                      <div className="audit-head">
                        <span><strong>{log.actor_name}</strong> ({log.actor_role})</span>
                        <span>{formatDate(log.created_at)}</span>
                      </div>
                      <div className="audit-change">
                        {log.action === 'created'
                          ? log.new_value
                          : `${log.field}: ${log.old_value ?? '—'} → ${log.new_value ?? '—'}`}
                      </div>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="muted">{t.noAudit}</p>
              )}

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
