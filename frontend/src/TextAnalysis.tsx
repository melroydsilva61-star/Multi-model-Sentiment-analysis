import { useState } from 'react'
import { Chip, ConfidenceBar, EmptyState, Icon, PageHeader, Panel, ScoreRing, SectionLabel } from './components/Ui'

type Emotion = { label: string; confidence: number; score?: number; distribution?: number; model_confidence?: number }
type Segment = { text: string; dominant_emotion: string; confidence: number; scores: Record<string, number> }
type AnalysisResult = {
  sentiment: string
  sentiment_scores?: Record<string, number>
  confidence: number
  mixed_sentiment: boolean
  emotion?: string
  dominant_emotion?: string
  emotion_confidence?: number
  emotions: Emotion[]
  emotion_distribution?: Record<string, number>
  emotion_segments?: Segment[]
  emotion_distribution_method?: string
  evidence: string[]
  context: Record<string, boolean>
  inference_ms: number
  chunks_analyzed: number
  sentences_analyzed?: number
  segments_analyzed?: number
}

const MAX_CHARS = 10000

function toneFor(label: string): 'green' | 'red' | 'cyan' | 'amber' {
  if (label === 'positive') return 'green'
  if (label === 'negative') return 'red'
  if (label === 'neutral') return 'cyan'
  return 'amber'
}

export default function TextAnalysis() {
  const [text, setText] = useState('')
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function analyze() {
    if (!text.trim()) {
      setError('Please enter some text to analyse.')
      return
    }
    if (text.length > MAX_CHARS) {
      setError(`Text must be ${MAX_CHARS} characters or fewer.`)
      return
    }
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const response = await fetch('/api/text/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      })
      const body = await response.json()
      if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`)
      setResult(body)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Text analysis failed.')
    } finally {
      setLoading(false)
    }
  }

  const activeContext = Object.entries(result?.context || {}).filter(([, active]) => active)

  return (
    <>
      <PageHeader
        eyebrow="Text intelligence"
        title="Understand the tone behind the words"
        description="Local transformer models classify sentiment, emotion and contextual cues without sending text off this machine."
        actions={<Chip tone="accent"><Icon name="spark" size={13} /> Live engine</Chip>}
      />

      <div className="analysis-grid">
        <Panel title="Input workspace" subtitle="Messages, reviews, paragraphs or emails" className="input-panel">
          <label className="field-label" htmlFor="text-input">Text to analyse</label>
          <textarea
            id="text-input"
            className="dark-textarea"
            value={text}
            onChange={(event) => setText(event.target.value)}
            placeholder="Paste text here..."
            rows={14}
            maxLength={MAX_CHARS}
          />
          <div className="input-footer">
            <span className="char-count">{text.length.toLocaleString()} / {MAX_CHARS.toLocaleString()}</span>
            <button type="button" className="primary-button" onClick={analyze} disabled={loading}>
              <Icon name={loading ? 'clock' : 'spark'} size={17} />
              {loading ? 'Analysing…' : 'Analyse text'}
            </button>
          </div>
          {loading && <div className="alert alert-info">Loading models on first use or running inference. Local CPU inference can take a few seconds.</div>}
          {error && <div className="alert alert-error">{error}</div>}
          <div className="privacy-note"><Icon name="shield" size={15} /> Processing runs locally; no cloud API is used.</div>
        </Panel>

        <div className="result-column">
          {!result ? (
            <Panel className="result-panel">
              <EmptyState
                title="Waiting for analysis"
                description="Submit text to see sentiment, emotions, confidence and the evidence behind the prediction."
                icon="text"
              />
            </Panel>
          ) : (
            <>
              <Panel className="hero-result">
                <div className="hero-result-main">
                  <ScoreRing value={result.confidence} label="sentiment confidence" />
                  <div>
                    <p className="eyebrow">Predicted sentiment</p>
                    <h2 className="result-title">{result.sentiment}</h2>
                    <div className="chip-row">
                      {result.mixed_sentiment && <Chip tone="warning">Mixed sentiment</Chip>}
                      <Chip tone="neutral">{result.inference_ms} ms</Chip>
                      <Chip tone="neutral">{result.chunks_analyzed} chunk{result.chunks_analyzed === 1 ? '' : 's'}</Chip>
                      {typeof result.segments_analyzed === 'number' && <Chip tone="neutral">{result.segments_analyzed} segment{result.segments_analyzed === 1 ? '' : 's'}</Chip>}
                    </div>
                  </div>
                </div>
                {result.sentiment_scores && (
                  <div className="score-list">
                    <p className="muted">Sentiment model confidence (per label)</p>
                    {Object.entries(result.sentiment_scores).map(([label, value]) => (
                      <ConfidenceBar key={label} label={label} value={value} tone={toneFor(label)} />
                    ))}
                  </div>
                )}
              </Panel>

              <Panel title="Emotion analysis" subtitle="Distribution is based on segment-level predictions; confidence is the model's mean probability.">
                <div className="hero-result-main" style={{ marginBottom: 12 }}>
                  <ScoreRing value={result.emotion_confidence ?? result.confidence} label="emotion confidence" />
                  <div>
                    <p className="eyebrow">Dominant emotion</p>
                    <h2 className="result-title">{result.dominant_emotion || result.emotion || 'neutral'}</h2>
                    <div className="chip-row">
                      <Chip tone="accent">Dominant = strongest overall evidence</Chip>
                    </div>
                  </div>
                </div>
                <SectionLabel>Emotion distribution (share of analyzed segments)</SectionLabel>
                <div className="score-list">
                  {result.emotions.map((emotion) => (
                    <ConfidenceBar key={`dist-${emotion.label}`} label={emotion.label} value={emotion.distribution ?? emotion.score ?? 0} />
                  ))}
                </div>
                <SectionLabel>Model confidence (mean probability per emotion)</SectionLabel>
                <div className="score-list">
                  {result.emotions.map((emotion) => (
                    <ConfidenceBar key={`conf-${emotion.label}`} label={emotion.label} value={emotion.model_confidence ?? emotion.confidence} tone="cyan" />
                  ))}
                </div>
                {result.emotion_distribution_method && <p className="muted" style={{ marginTop: 12 }}>{result.emotion_distribution_method}</p>}
              </Panel>

              {result.emotion_segments && result.emotion_segments.length > 0 && (
                <Panel title="Segment-level emotions" subtitle="How each sentence/clause was interpreted">
                  <div className="segment-list">
                    {result.emotion_segments.map((seg, index) => (
                      <div key={`${index}-${seg.dominant_emotion}`} className="segment-card">
                        <div className="segment-head">
                          <Chip tone={seg.dominant_emotion === 'ambiguous' ? 'warning' : 'neutral'}>{seg.dominant_emotion}</Chip>
                          <span className="muted">confidence {Math.round(seg.confidence * 100)}%</span>
                        </div>
                        <p className="segment-text">{seg.text}</p>
                      </div>
                    ))}
                  </div>
                </Panel>
              )}

              <Panel title="Evidence and context" subtitle="Signals that influenced the interpretation">
                <SectionLabel>Important words and phrases</SectionLabel>
                <div className="chip-row">
                  {result.evidence.length ? result.evidence.map((item) => <Chip key={item}>{item}</Chip>) : <span className="muted">No salient evidence detected.</span>}
                </div>
                <SectionLabel>Context cues</SectionLabel>
                <div className="chip-row">
                  {activeContext.length ? activeContext.map(([key]) => <Chip key={key} tone="warning">{key.replace(/_/g, ' ')}</Chip>) : <span className="muted">No contextual flags detected.</span>}
                </div>
              </Panel>
            </>
          )}
        </div>
      </div>
    </>
  )
}
