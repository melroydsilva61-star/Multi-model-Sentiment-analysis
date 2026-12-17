import { useState } from 'react'

type Emotion = { label: string; confidence: number }
type AnalysisResult = {
  sentiment: string
  confidence: number
  mixed_sentiment: boolean
  emotions: Emotion[]
  evidence: string[]
  context: Record<string, boolean>
  inference_ms: number
  chunks_analyzed: number
}

const MAX_CHARS = 10000

export default function TextAnalysis() {
  const [text, setText] = useState('')
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function analyze() {
    if (!text.trim()) {
      setError('Please enter some text.')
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
      setError(cause instanceof Error ? cause.message : 'Analysis failed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="app">
      <section className="hero">
        <p className="eyebrow">Stage 2 · Text AI</p>
        <h1>Text Sentiment &amp; Emotion</h1>
        <p className="subtitle">Local pretrained models analyse sentiment, emotions and contextual cues.</p>
      </section>

      <section className="panel">
        <label htmlFor="text-input">Text to analyse</label>
        <textarea
          id="text-input"
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder="Paste a message, review, paragraph or email..."
          rows={8}
          maxLength={MAX_CHARS}
        />
        <div className="controls">
          <span>{text.length}/{MAX_CHARS} characters</span>
          <button type="button" onClick={analyze} disabled={loading}>
            {loading ? 'Analysing...' : 'Analyse'}
          </button>
        </div>
        {loading && <p className="loading">Loading models or running inference. First run may take longer.</p>}
        {error && <p className="error">{error}</p>}
      </section>

      {result && (
        <section className="results">
          <article className="card result">
            <h2>Sentiment</h2>
            <p className="big">{result.sentiment}</p>
            {result.mixed_sentiment && <span className="tag">Mixed sentiment detected</span>}
            <div className="bar"><span style={{ width: `${Math.round(result.confidence * 100)}%` }} /></div>
            <p className="muted">Confidence: {(result.confidence * 100).toFixed(1)}%</p>
            <p className="muted">Inference: {result.inference_ms} ms · chunks: {result.chunks_analyzed}</p>
          </article>

          <article className="card result">
            <h2>Emotions</h2>
            {result.emotions.map((emotion) => (
              <div className="emotion" key={emotion.label}>
                <div><span>{emotion.label}</span><span>{(emotion.confidence * 100).toFixed(1)}%</span></div>
                <div className="bar"><span style={{ width: `${Math.round(emotion.confidence * 100)}%` }} /></div>
              </div>
            ))}
          </article>

          <article className="card result wide">
            <h2>Important words &amp; phrases</h2>
            <div className="chips">
              {result.evidence.length ? result.evidence.map((item) => <span className="chip" key={item}>{item}</span>) : <span className="muted">No salient evidence found.</span>}
            </div>
            <h2 className="context-title">Context cues</h2>
            <div className="chips">
              {Object.entries(result.context).filter(([, active]) => active).map(([key]) => <span className="chip" key={key}>{key.replace(/_/g, ' ')}</span>)}
              {!Object.values(result.context).some(Boolean) && <span className="muted">No contextual flags detected.</span>}
            </div>
          </article>
        </section>
      )}
    </main>
  )
}
