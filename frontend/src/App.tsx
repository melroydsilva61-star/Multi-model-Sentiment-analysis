import { useEffect, useState } from 'react'
import Dashboard, { type Page } from './Dashboard'
import ImageAnalysis from './ImageAnalysis'
import TextAnalysis from './TextAnalysis'
import { Icon, StatusDot, type IconName } from './components/Ui'

type Health = { status: string; app: string } | null

type NavItem = { label: string; icon: IconName; page?: Page }

const NAV_ITEMS: NavItem[] = [
  { label: 'Overview', icon: 'overview', page: 'overview' },
  { label: 'Text intelligence', icon: 'text', page: 'text' },
  { label: 'Image intelligence', icon: 'image', page: 'image' },
  { label: 'Audio intelligence', icon: 'audio' },
  { label: 'Video intelligence', icon: 'video' },
  { label: 'Documents', icon: 'documents' },
]

const PAGE_TITLES: Record<Page, string> = {
  overview: 'Overview',
  text: 'Text intelligence',
  image: 'Image intelligence',
}

export default function App() {
  const [page, setPage] = useState<Page>('overview')
  const [health, setHealth] = useState<Health>(null)
  const [healthError, setHealthError] = useState('')
  const [menuOpen, setMenuOpen] = useState(false)

  useEffect(() => {
    fetch('/api/health')
      .then((response) => {
        if (!response.ok) throw new Error(`Backend returned ${response.status}`)
        return response.json() as Promise<Health>
      })
      .then(setHealth)
      .catch((cause: Error) => setHealthError(cause.message))
  }, [])

  function navigate(next: Page) {
    setPage(next)
    setMenuOpen(false)
  }

  const online = Boolean(health && !healthError)
  const statusLabel = health ? 'Backend online' : healthError ? 'Backend offline' : 'Checking backend'

  return (
    <div className={`app-shell ${menuOpen ? 'menu-open' : ''}`}>
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark"><Icon name="spark" size={22} /></span>
          <div><strong>Sentient</strong><small>Multimodal Intelligence</small></div>
        </div>

        <p className="nav-label">Analysis workspace</p>
        <nav className="sidebar-nav">
          {NAV_ITEMS.map((item) => item.page ? (
            <button
              type="button"
              key={item.label}
              className={`nav-item ${page === item.page ? 'active' : ''}`}
              onClick={() => navigate(item.page as Page)}
            >
              <Icon name={item.icon} size={18} />
              <span>{item.label}</span>
              {item.page !== 'overview' && item.page === 'image' && <span className="nav-live">Live</span>}
            </button>
          ) : (
            <div className="nav-item disabled" key={item.label}>
              <Icon name={item.icon} size={18} />
              <span>{item.label}</span>
              <span className="nav-soon">Soon</span>
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <Icon name="shield" size={18} />
          <div><strong>Local-first</strong><small>Models cached on this device</small></div>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <button type="button" className="menu-toggle" onClick={() => setMenuOpen(!menuOpen)} aria-label="Toggle navigation">
            <Icon name="layers" size={20} />
          </button>
          <div className="breadcrumb"><span>Workspace</span><Icon name="arrow" size={14} /><strong>{PAGE_TITLES[page]}</strong></div>
          <div className="topbar-actions">
            <StatusDot online={online} label={statusLabel} />
            <span className="build-pill">Local runtime</span>
          </div>
        </header>

        <main className="workspace">
          {page === 'overview' && <Dashboard onNavigate={navigate} healthOnline={online} />}
          {page === 'text' && <TextAnalysis />}
          {page === 'image' && <ImageAnalysis />}
        </main>
      </div>

      {menuOpen && <button type="button" className="scrim" onClick={() => setMenuOpen(false)} aria-label="Close navigation" />}
    </div>
  )
}
