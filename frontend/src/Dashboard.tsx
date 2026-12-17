import { useEffect, useMemo, useState } from 'react'
import { Chip, Donut, EmptyState, Icon, PageHeader, Panel, StatCard, StatusDot, type DonutSegment, type IconName } from './components/Ui'

export type Page = 'overview' | 'text' | 'image'

type StoredAnalysis = {
  id: number
  modality: string
  status: string
  result: string | null
  created_at: string | null
}

type ResultData = {
  sentiment?: string
  confidence?: number
  mixed_sentiment?: boolean
  visual?: { sentiment?: { label?: string; confidence?: number } }
  ocr?: { sentiment?: { label?: string; confidence?: number } }
  combined?: { label?: string; confidence?: number; sufficient_evidence?: boolean }
}

type ParsedAnalysis = StoredAnalysis & { data: ResultData | null; sentiment: string; confidence: number | null }

const MODALITY_ICONS: Record<string, IconName> = {
  text: 'text',
  image: 'image',
  audio: 'audio',
  video: 'video',
  documents: 'documents',
}

const SENTIMENT_COLORS: Record<string, string> = {
  positive: '#34d399',
  negative: '#fb7185',
  neutral: '#38bdf8',
  mixed: '#fbbf24',
}

function parseResult(raw: string | null): ResultData | null {
  if (!raw) return null
  try {
    return JSON.parse(raw) as ResultData
  } catch {
    return null
  }
}

function sentimentOf(data: ResultData | null): string {
  if (!data) return 'unlabelled'
  if (typeof data.sentiment === 'string') return data.sentiment
  if (data.combined?.sufficient_evidence && typeof data.combined.label === 'string') return data.combined.label
  if (typeof data.ocr?.sentiment?.label === 'string') return data.ocr.sentiment.label
  if (typeof data.visual?.sentiment?.label === 'string') return data.visual.sentiment.label
  return 'unlabelled'
}

function confidenceOf(data: ResultData | null): number | null {
  if (!data) return null
  if (typeof data.confidence === 'number') return data.confidence
  if (typeof data.ocr?.sentiment?.confidence === 'number') return data.ocr.sentiment.confidence
  if (typeof data.visual?.sentiment?.confidence === 'number') return data.visual.sentiment.confidence
  return null
}

function toneOf(sentiment: string): 'neutral' | 'success' | 'danger' | 'accent' | 'warning' {
  if (sentiment === 'positive') return 'success'
  if (sentiment === 'negative') return 'danger'
  if (sentiment === 'neutral') return 'accent'
  if (sentiment === 'mixed') return 'warning'
  return 'neutral'
}

function formatDate(value: string | null): string {
  if (!value) return '—'
  const parsed = new Date(value.includes(' ') ? value.replace(' ', 'T') : value)
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString()
}

export default function Dashboard({ onNavigate, healthOnline }: { onNavigate: (page: Page) => void; healthOnline: boolean }) {
  const [analyses, setAnalyses] = useState<StoredAnalysis[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    fetch('/api/analyses')
      .then((response) => {
        if (!response.ok) throw new Error(`History request failed (${response.status})`)
        return response.json() as Promise<StoredAnalysis[]>
      })
      .then(setAnalyses)
      .catch((cause: Error) => setError(cause.message))
      .finally(() => setLoading(false))
  }, [])

  const parsed = useMemo<ParsedAnalysis[]>(
    () => analyses.map((item) => {
      const data = parseResult(item.result)
      return { ...item, data, sentiment: sentimentOf(data), confidence: confidenceOf(data) }
    }),
    [analyses],
  )

  const confidences = parsed.map((item) => item.confidence).filter((value): value is number => typeof value === 'number')
  const averageConfidence = confidences.length ? confidences.reduce((sum, value) => sum + value, 0) / confidences.length : null
  const completed = parsed.filter((item) => item.status === 'completed').length
  const activeModalities = new Set(parsed.filter((item) => item.status === 'completed').map((item) => item.modality)).size
  const sentimentCounts = parsed.reduce<Record<string, number>>((counts, item) => {
    if (['positive', 'negative', 'neutral', 'mixed'].includes(item.sentiment)) {
      counts[item.sentiment] = (counts[item.sentiment] || 0) + 1
    }
    return counts
  }, {})
  const segments: DonutSegment[] = Object.entries(sentimentCounts).map(([label, value]) => ({ label, value, color: SENTIMENT_COLORS[label] || '#8b5cf6' }))
  const modalityCounts = parsed.reduce<Record<string, number>>((counts, item) => {
    counts[item.modality] = (counts[item.modality] || 0) + 1
    return counts
  }, {})

  return (
    <>
      <PageHeader
        eyebrow="Intelligence overview"
        title="Your analysis command centre"
        description="Live results from the local database, with quick access to every available engine."
        actions={<StatusDot online={healthOnline} label={healthOnline ? 'Backend online' : 'Backend offline'} />}
      />

      <div className="stat-grid">
        <StatCard label="Total analyses" value={loading ? '…' : String(parsed.length)} hint="stored in SQLite" icon="layers" />
        <StatCard label="Completed" value={loading ? '…' : String(completed)} hint="successful predictions" icon="shield" />
        <StatCard label="Avg confidence" value={averageConfidence === null ? '—' : `${Math.round(averageConfidence * 100)}%`} hint="across scored results" icon="activity" />
        <StatCard label="Active modalities" value={loading ? '…' : String(activeModalities)} hint="with completed results" icon="spark" />
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="dashboard-grid">
        <Panel title="Recent analysis history" subtitle="Newest stored results first" className="history-panel">
          {loading ? <div className="skeleton-lines"><span /><span /><span /></div> : parsed.length === 0 ? (
            <EmptyState title="No analyses yet" description="Run a text or image analysis to populate this history." icon="clock" />
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead><tr><th>ID</th><th>Modality</th><th>Result</th><th>Confidence</th><th>Created</th></tr></thead>
                <tbody>
                  {parsed.slice(0, 7).map((item) => (
                    <tr key={item.id}>
                      <td>#{item.id}</td>
                      <td><span className="modality-cell"><Icon name={MODALITY_ICONS[item.modality] || 'spark'} size={14} />{item.modality}</span></td>
                      <td><Chip tone={toneOf(item.sentiment)}>{item.sentiment}</Chip></td>
                      <td>{item.confidence === null ? '—' : `${Math.round(item.confidence * 100)}%`}</td>
                      <td className="muted-cell">{formatDate(item.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        <div className="dashboard-side">
          <Panel title="Sentiment distribution" subtitle="From stored analysis results">
            {segments.length === 0 ? (
              <EmptyState title="No distribution yet" description="Sentiment counts appear after your first analyses." icon="chart" />
            ) : (
              <div className="distribution">
                <Donut segments={segments} total={parsed.length} />
                <div className="legend">
                  {segments.map((segment) => (
                    <div className="legend-row" key={segment.label}>
                      <span className="legend-dot" style={{ background: segment.color }} />
                      <span className="legend-label">{segment.label}</span>
                      <strong>{segment.value}</strong>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </Panel>

          <Panel title="Modality coverage" subtitle="Analyses recorded by input type">
            {parsed.length === 0 ? (
              <EmptyState title="No modality data" description="Coverage will update automatically." icon="layers" />
            ) : (
              <div className="modality-list">
                {Object.entries(modalityCounts).map(([modality, count]) => (
                  <div className="modality-row" key={modality}>
                    <span><Icon name={MODALITY_ICONS[modality] || 'spark'} size={16} />{modality}</span>
                    <div className="mini-track"><span style={{ width: `${Math.round((count / parsed.length) * 100)}%` }} /></div>
                    <strong>{count}</strong>
                  </div>
                ))}
              </div>
            )}
          </Panel>
        </div>
      </div>

      <Panel title="Quick access" subtitle="Launch an analysis engine">
        <div className="quick-grid">
          <button type="button" className="quick-card active" onClick={() => onNavigate('text')}>
            <span className="quick-icon"><Icon name="text" size={22} /></span>
            <span><strong>Text intelligence</strong><small>Sentiment, emotions, evidence and context</small></span>
            <Icon name="arrow" size={18} />
          </button>
          <button type="button" className="quick-card active" onClick={() => onNavigate('image')}>
            <span className="quick-icon"><Icon name="image" size={22} /></span>
            <span><strong>Image intelligence</strong><small>Visual labels, expressions and embedded text</small></span>
            <Icon name="arrow" size={18} />
          </button>
          {(['audio', 'video', 'documents'] as const).map((modality) => (
            <div className="quick-card locked" key={modality}>
              <span className="quick-icon"><Icon name={MODALITY_ICONS[modality]} size={22} /></span>
              <span><strong>{modality[0].toUpperCase() + modality.slice(1)} intelligence</strong><small>Engine planned for a later stage</small></span>
              <Chip>Soon</Chip>
            </div>
          ))}
        </div>
      </Panel>
    </>
  )
}
