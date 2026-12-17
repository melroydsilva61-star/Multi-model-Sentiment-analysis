import { useEffect, useState, type DragEvent } from 'react'
import { Chip, ConfidenceBar, EmptyState, Icon, PageHeader, Panel, ScoreRing, SectionLabel } from './components/Ui'

const MAX_BYTES = 12 * 1024 * 1024
const ALLOWED_EXTENSIONS = ['jpg', 'jpeg', 'png', 'webp']
const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp']

type LabelScore = { label: string; confidence: number }
type Visual = {
  model: string
  labels: LabelScore[]
  description: string
  scene_hints: string[]
  sentiment: { label: string; confidence: number; evidence: string[] }
}
type Face = {
  box: { x: number; y: number; width: number; height: number }
  dominant_expression: string
  confidence: number
  scores: LabelScore[]
}
type Facial = {
  model: string
  detector: string
  faces_detected: number
  predictions: Face[]
  note: string
}
type Ocr = {
  status: string
  engine: string
  text: string
  segments: { text: string; confidence: number }[]
  average_confidence?: number
  sentiment?: {
    label: string
    confidence: number
    mixed: boolean
    emotions: LabelScore[]
    evidence: string[]
  } | null
  error?: string
}
type Combined = {
  label: string
  confidence: number
  sufficient_evidence: boolean
  basis: string[]
  note: string
}
type ImageResult = {
  filename: string
  dimensions: { width: number; height: number }
  size_bytes: number
  visual: Visual
  facial: Facial
  ocr: Ocr
  combined: Combined
  limitations: string[]
  processing_ms: number
}

function chipToneFor(label: string): 'neutral' | 'success' | 'danger' | 'accent' | 'warning' {
  if (label === 'positive' || label === 'happiness') return 'success'
  if (label === 'negative' || label === 'anger' || label === 'sadness' || label === 'fear' || label === 'disgust') return 'danger'
  if (label === 'neutral') return 'accent'
  return 'warning'
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export default function ImageAnalysis() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [dragging, setDragging] = useState(false)
  const [result, setResult] = useState<ImageResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => () => {
    if (preview) URL.revokeObjectURL(preview)
  }, [preview])

  function selectFile(selected: File) {
    const extension = selected.name.split('.').pop()?.toLowerCase() || ''
    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      setError('Only JPG, JPEG, PNG and WEBP images are supported.')
      return
    }
    if (selected.type && !ALLOWED_MIME_TYPES.includes(selected.type)) {
      setError('The selected file has an unsupported image type.')
      return
    }
    if (selected.size > MAX_BYTES) {
      setError('Image must be 12 MB or smaller.')
      return
    }
    setError('')
    setResult(null)
    setFile(selected)
    setPreview(URL.createObjectURL(selected))
  }

  function clearFile() {
    setFile(null)
    setResult(null)
    setError('')
    if (preview) URL.revokeObjectURL(preview)
    setPreview('')
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setDragging(false)
    const dropped = event.dataTransfer.files[0]
    if (dropped) selectFile(dropped)
  }

  async function analyze() {
    if (!file) {
      setError('Choose an image first.')
      return
    }
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const body = new FormData()
      body.append('file', file)
      const response = await fetch('/api/image/analyze', { method: 'POST', body })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`)
      setResult(payload)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Image analysis failed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <>
      <PageHeader
        eyebrow="Image intelligence"
        title="See the signals inside every image"
        description="Visual labels, facial expressions and embedded text are analysed separately, then combined only when evidence agrees."
        actions={<Chip tone="accent"><Icon name="image" size={13} /> JPG · PNG · WEBP</Chip>}
      />

      <div className="analysis-grid">
        <div className="input-stack">
          <Panel title="Upload image" subtitle="Drag and drop or browse a local file">
            <div
              className={`dropzone ${dragging ? 'dragging' : ''}`}
              onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
            >
              <span className="drop-icon"><Icon name="upload" size={28} /></span>
              <h3>Drop an image here</h3>
              <p>JPG, JPEG, PNG or WEBP · max 12 MB</p>
              <label className="file-button" htmlFor="image-input">Browse files</label>
              <input
                id="image-input"
                className="visually-hidden"
                type="file"
                accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                onChange={(event) => {
                  const selected = event.target.files?.[0]
                  if (selected) selectFile(selected)
                }}
              />
            </div>

            {file && (
              <div className="file-preview">
                <img src={preview} alt="Selected image preview" />
                <div className="file-meta">
                  <strong>{file.name}</strong>
                  <span>{formatBytes(file.size)}</span>
                  <button type="button" className="text-button" onClick={clearFile}>Remove</button>
                </div>
              </div>
            )}

            <div className="input-footer">
              <span className="char-count">{file ? 'Ready for analysis' : 'No file selected'}</span>
              <button type="button" className="primary-button" onClick={analyze} disabled={!file || loading}>
                <Icon name={loading ? 'clock' : 'spark'} size={17} />
                {loading ? 'Analysing…' : 'Analyse image'}
              </button>
            </div>
            {loading && <div className="alert alert-info">Running visual, face, OCR and text models sequentially. First use may download local model weights.</div>}
            {error && <div className="alert alert-error">{error}</div>}
            <div className="privacy-note"><Icon name="shield" size={15} /> Image and extracted text stay on this machine.</div>
          </Panel>
        </div>

        <div className="result-column">
          {!result ? (
            <Panel className="result-panel">
              <EmptyState
                title="No image results yet"
                description="Upload an image to inspect visual content, visible expressions and any embedded text."
                icon="image"
              />
            </Panel>
          ) : (
            <>
              <Panel title="Combined interpretation" subtitle="Only produced when independent signals agree" className="hero-result">
                <div className="hero-result-main">
                  <ScoreRing value={result.combined.sufficient_evidence ? result.combined.confidence : 0} label={result.combined.sufficient_evidence ? 'agreement' : 'no consensus'} />
                  <div>
                    <h2 className="result-title">{result.combined.label}</h2>
                    <p className="muted">{result.combined.note}</p>
                    <div className="chip-row">
                      {result.combined.basis.map((item) => <Chip key={item}>{item}</Chip>)}
                    </div>
                  </div>
                </div>
              </Panel>

              <Panel title="Visual content" subtitle={result.visual.description}>
                <div className="split-result">
                  <div>
                    <SectionLabel>Image sentiment</SectionLabel>
                    <div className="inline-score">
                      <ScoreRing value={result.visual.sentiment.confidence} label={result.visual.sentiment.label} />
                      <div className="chip-row">
                        {result.visual.sentiment.evidence.map((item) => <Chip key={item} tone={chipToneFor(result.visual.sentiment.label)}>{item}</Chip>)}
                      </div>
                    </div>
                  </div>
                  <div>
                    <SectionLabel>Detected labels</SectionLabel>
                    <div className="score-list compact">
                      {result.visual.labels.map((item) => <ConfidenceBar key={item.label} label={item.label} value={item.confidence} />)}
                    </div>
                    <SectionLabel>Scene hints</SectionLabel>
                    <div className="chip-row">
                      {result.visual.scene_hints.map((hint) => <Chip key={hint}>{hint}</Chip>)}
                    </div>
                  </div>
                </div>
              </Panel>

              <Panel title="Facial expressions" subtitle={`${result.facial.faces_detected} face${result.facial.faces_detected === 1 ? '' : 's'} detected`}>
                {result.facial.faces_detected === 0 ? (
                  <EmptyState title="No faces detected" description="The image can still be analysed for visual content and text." icon="shield" />
                ) : (
                  <div className="face-grid">
                    {result.facial.predictions.map((face, index) => (
                      <article className="face-card" key={`${face.box.x}-${index}`}>
                        <div className="face-card-head">
                          <strong>Face {index + 1}</strong>
                          <Chip tone={chipToneFor(face.dominant_expression)}>{face.dominant_expression}</Chip>
                        </div>
                        <div className="score-list compact">
                          {face.scores.slice(0, 4).map((score) => <ConfidenceBar key={score.label} label={score.label} value={score.confidence} />)}
                        </div>
                      </article>
                    ))}
                  </div>
                )}
                <p className="disclaimer"><Icon name="shield" size={14} /> {result.facial.note}</p>
              </Panel>

              <Panel title="Embedded text" subtitle={`OCR engine: ${result.ocr.engine}`}>
                <div className="chip-row">
                  <Chip tone={result.ocr.status === 'success' ? 'success' : result.ocr.status === 'unavailable' || result.ocr.status === 'failed' ? 'danger' : 'neutral'}>
                    {result.ocr.status.replace(/_/g, ' ')}
                  </Chip>
                  {typeof result.ocr.average_confidence === 'number' && <Chip>{Math.round(result.ocr.average_confidence * 100)}% read confidence</Chip>}
                </div>
                {result.ocr.text ? <pre className="ocr-text">{result.ocr.text}</pre> : <p className="muted">No readable text extracted.</p>}
                {result.ocr.error && <div className="alert alert-info">{result.ocr.error}</div>}
                {result.ocr.sentiment && (
                  <div className="ocr-sentiment">
                    <div className="inline-score">
                      <ScoreRing value={result.ocr.sentiment.confidence} label={result.ocr.sentiment.label} />
                      <div className="score-list grow">
                        {result.ocr.sentiment.emotions.map((emotion) => <ConfidenceBar key={emotion.label} label={emotion.label} value={emotion.confidence} />)}
                      </div>
                    </div>
                    <SectionLabel>Text evidence</SectionLabel>
                    <div className="chip-row">
                      {result.ocr.sentiment.evidence.map((item) => <Chip key={item}>{item}</Chip>)}
                    </div>
                  </div>
                )}
              </Panel>

              <Panel title="Evidence and limitations" subtitle={`Processed in ${result.processing_ms} ms · ${result.dimensions.width}×${result.dimensions.height}`}>
                <ul className="limitation-list">
                  {result.limitations.map((item) => <li key={item}><Icon name="shield" size={14} />{item}</li>)}
                </ul>
              </Panel>
            </>
          )}
        </div>
      </div>
    </>
  )
}
