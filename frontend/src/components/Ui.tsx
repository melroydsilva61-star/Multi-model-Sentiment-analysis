import type { ReactNode } from 'react'

export type IconName =
  | 'overview'
  | 'text'
  | 'image'
  | 'audio'
  | 'video'
  | 'documents'
  | 'upload'
  | 'spark'
  | 'clock'
  | 'shield'
  | 'activity'
  | 'layers'
  | 'chart'
  | 'arrow'

const ICON_PATHS: Record<IconName, ReactNode> = {
  overview: <><rect x="3" y="3" width="7" height="7" rx="2" /><rect x="14" y="3" width="7" height="7" rx="2" /><rect x="3" y="14" width="7" height="7" rx="2" /><rect x="14" y="14" width="7" height="7" rx="2" /></>,
  text: <><path d="M5 5h14" /><path d="M5 10h14" /><path d="M5 15h9" /><path d="M5 20h6" /></>,
  image: <><rect x="3" y="4" width="18" height="16" rx="3" /><circle cx="8.5" cy="9.5" r="1.5" /><path d="m4 17 5-5 4 4 3-3 4 4" /></>,
  audio: <><path d="M4 10v4" /><path d="M8 7v10" /><path d="M12 4v16" /><path d="M16 8v8" /><path d="M20 10v4" /></>,
  video: <><rect x="3" y="5" width="13" height="14" rx="3" /><path d="m16 10 5-3v10l-5-3" /></>,
  documents: <><path d="M6 3h8l4 4v14H6z" /><path d="M14 3v5h4" /><path d="M9 12h6" /><path d="M9 16h6" /></>,
  upload: <><path d="M12 16V4" /><path d="m7 9 5-5 5 5" /><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" /></>,
  spark: <><path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z" /><path d="m19 16 .8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z" /></>,
  clock: <><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></>,
  shield: <><path d="M12 3 5 6v5c0 4.5 3 7.6 7 10 4-2.4 7-5.5 7-10V6z" /><path d="m9 12 2 2 4-4" /></>,
  activity: <><path d="M3 12h4l2.5-7 5 14 2.5-7h4" /></>,
  layers: <><path d="m12 3 9 5-9 5-9-5z" /><path d="m3 13 9 5 9-5" /></>,
  chart: <><path d="M4 20V10" /><path d="M10 20V4" /><path d="M16 20v-7" /><path d="M22 20H2" /></>,
  arrow: <><path d="M5 12h14" /><path d="m13 6 6 6-6 6" /></>,
}

export function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  return (
    <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {ICON_PATHS[name]}
    </svg>
  )
}

export function PageHeader({ eyebrow, title, description, actions }: { eyebrow: string; title: string; description: string; actions?: ReactNode }) {
  return (
    <header className="page-header">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        <p className="page-description">{description}</p>
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </header>
  )
}

export function Panel({ title, subtitle, children, className = '', actions }: { title?: string; subtitle?: string; children: ReactNode; className?: string; actions?: ReactNode }) {
  return (
    <section className={`panel ${className}`}>
      {(title || actions) && (
        <div className="panel-heading">
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p>{subtitle}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  )
}

export function StatCard({ label, value, hint, icon }: { label: string; value: string; hint: string; icon: IconName }) {
  return (
    <article className="stat-card">
      <span className="stat-icon"><Icon name={icon} size={18} /></span>
      <div>
        <p className="stat-label">{label}</p>
        <p className="stat-value">{value}</p>
        <p className="stat-hint">{hint}</p>
      </div>
    </article>
  )
}

export function ScoreRing({ value, label }: { value: number; label: string }) {
  const clamped = Math.min(1, Math.max(0, value))
  return (
    <div className="score-ring" style={{ background: `conic-gradient(var(--accent) ${clamped * 100}%, rgba(139, 92, 246, 0.12) 0)` }}>
      <div className="score-ring-inner">
        <strong>{Math.round(clamped * 100)}%</strong>
        <span>{label}</span>
      </div>
    </div>
  )
}

export type DonutSegment = { label: string; value: number; color: string }

export function Donut({ segments, total }: { segments: DonutSegment[]; total: number }) {
  const sum = segments.reduce((acc, segment) => acc + segment.value, 0)
  let cursor = 0
  const stops = sum
    ? segments.map((segment) => {
        const start = cursor
        cursor += (segment.value / sum) * 100
        return `${segment.color} ${start}% ${cursor}%`
      })
    : ['rgba(148, 163, 184, 0.18) 0% 100%']
  return (
    <div className="donut" style={{ background: `conic-gradient(${stops.join(', ')})` }}>
      <div className="donut-inner">
        <strong>{sum}</strong>
        <span>of {total}</span>
      </div>
    </div>
  )
}

export function ConfidenceBar({ label, value, tone = 'violet' }: { label: string; value: number; tone?: 'violet' | 'green' | 'red' | 'cyan' | 'amber' }) {
  const width = `${Math.min(100, Math.max(0, value * 100))}%`
  return (
    <div className="confidence-row">
      <div className="confidence-label"><span>{label}</span><span>{Math.round(value * 100)}%</span></div>
      <div className={`confidence-track tone-${tone}`}><span style={{ width }} /></div>
    </div>
  )
}

export function Chip({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'accent' | 'success' | 'danger' | 'warning' }) {
  return <span className={`chip chip-${tone}`}>{children}</span>
}

export function EmptyState({ title, description, icon = 'spark' }: { title: string; description: string; icon?: IconName }) {
  return (
    <div className="empty-state">
      <span className="empty-icon"><Icon name={icon} size={26} /></span>
      <h3>{title}</h3>
      <p>{description}</p>
    </div>
  )
}

export function SectionLabel({ children }: { children: ReactNode }) {
  return <p className="section-label">{children}</p>
}

export function StatusDot({ online, label }: { online: boolean; label: string }) {
  return <span className={`status-dot ${online ? 'online' : 'offline'}`}><i />{label}</span>
}
