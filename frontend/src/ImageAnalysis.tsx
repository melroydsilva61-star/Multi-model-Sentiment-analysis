import { useEffect, useState, type DragEvent } from 'react'
import { Chip, ConfidenceBar, EmptyState, Icon, PageHeader, Panel, ScoreRing, SectionLabel } from './components/Ui'

const MAX_BYTES = 12 * 1024 * 1024
const ALLOWED_EXTENSIONS = ['jpg', 'jpeg', 'png', 'webp']
const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp']

type Box = { x: number; y: number; width: number; height: number }
type LabelScore = { label: string; confidence: number }
type DetectedObject = LabelScore & { box: Box }
type Visual = {
  model: string
  classification_model: string
  labels: DetectedObject[]
  classification_labels: LabelScore[]
  weak_classification_labels: LabelScore[]
  description: string
  scene_hints: string[]
  sentiment: {
    label: string
    confidence: number
    evidence: string[]
    signals: { source: string; label: string; confidence: number }[]
    uncertain: boolean
    note: string
  }
  confidence_threshold: number
  note: string
}
type Face = {
  face_id: number
  box: Box
  dominant_expression: string
  confidence: number
  scores: LabelScore[]
  note: string
}
type Facial = {
  model: string
  detector: string
  faces_detected: number
  predictions: Face[]
  note: string
}
type Scene = {
  category: string
  description: string
  evidence: string[]
  contextual_clues: string[]
  supporting_classification_labels: string[]
  sentiment_cue: { description: string; sentiment: string; confidence: number } | null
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
  conflicting_signals: string[]
  signal_groups: string[]
  note: string
}
type ImageResult = {
  filename: string
  dimensions: { width: number; height: number }
  size_bytes: number
  visual: Visual
  scene: Scene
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
  if (label === 'insufficient_evidence' || label === 'uncertain') return 'warning'
  return 'neutral'
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function boxStyle(box: Box, width: number, height: number) {
  return {
    left: `${(box.x / width) * 100}%`,
    top: `${(box.y / height) * 100}%`,
    width: `${(box.width / width) * 100}%`,
    height: `${(box.height / height) * 100}%`,
  }
}

function FaceThumb({ src, box, dimensions }: { src: string; box: Box; dimensions: { width: number; height: number } }) {
  return (
    <div className="face-thumb" style={{ aspectRatio: `${box.width} / ${box.height}` }}>
      <img
        src={src}
        alt="Detected face crop"
        style={{
          width: `${(dimensions.width / box.width) * 100}%`,
          height: `${(dimensions.height / box.height) * 100}%`,
          left: `${(-box.x / box.width) * 100}%`,
          top: `${(-box.y / box.height) * 100}%`,
        }}
      />
    </div>
  )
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

  const activeContext = Object.entries(result?.ocr?.sentiment?.evidence || {})

  return (
    <>
      <PageHeader
        eyebrow="Image intelligence"
        title="See the signals inside every image"
        description="Objects, visible expressions, scene context and embedded text are analysed separately, then combined only when independent evidence agrees."
        actions={<Chip tone="accent"><Icon name="image" size={13} /> JPG / PNG / WEBP</Chip>}
      />

      <div className="analysis-grid">
        <div className="input-stack">
          <Panel title="Uploaded image preview" subtitle="Original image and local file information">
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
              <>
                {result ? (
                  <div className="annotated-image">
                    <img src={preview} alt="Uploaded image with detection overlays" />
                    {result.visual.labels.map((item, index) => (
                      <span
                        className="overlay-box object-box"
                        key={`object-${index}`}
                        style={boxStyle(item.box, result.dimensions.width, result.dimensions.height)}
                      >
                        <small>{item.label} {Math.round(item.confidence * 100)}%</small>
                      </span>
                    ))}
                    {result.facial.predictions.map((face) => (
                      <span
                        className="overlay-box face-box"
                        key={`face-${face.face_id}`}
                        style={boxStyle(face.box, result.dimensions.width, result.dimensions.height)}
                      >
                        <small>Face {face.face_id}</small>
                      </span>
                    ))}
                  </div>
                ) : (
                  <div className="file-preview">
                    <img src={preview} alt="Selected image preview" />
                    <div className="file-meta">
                      <strong>{file.name}</strong>
                      <span>{formatBytes(file.size)}</span>
                      <button type="button" className="text-button" onClick={clearFile}>Remove</button>
                    </div>
                  </div>
                )}
                {result && (
                  <div className="file-meta result-file-meta">
                    <strong>{result.filename}</strong>
                    <span>{result.dimensions.width} × {result.dimensions.height} · {formatBytes(result.size_bytes)}</span>
                    <span>{result.visual.labels.length} localized object{result.visual.labels.length === 1 ? '' : 's'} · {result.facial.faces_detected} face{result.facial.faces_detected === 1 ? '' : 's'}</span>
                  </div>
                )}
              </>
            )}

            <div className="input-footer">
              <span className="char-count">{file ? 'Ready for analysis' : 'No file selected'}</span>
              <button type="button" className="primary-button" onClick={analyze} disabled={!file || loading}>
                <Icon name={loading ? 'clock' : 'spark'} size={17} />
                {loading ? 'Analysing…' : 'Analyse image'}
              </button>
            </div>
            {loading && <div className="alert alert-info">Running local detection, expression, OCR and text models. First use may download model weights.</div>}
            {error && <div className="alert alert-error">{error}</div>}
            <div className="privacy-note"><Icon name="shield" size={15} /> Image and extracted text stay on this machine.</div>
          </Panel>
        </div>

        <div className="result-column">
          {!result ? (
            <Panel className="result-panel">
              <EmptyState
                title="No image results yet"
                description="Upload an image to inspect localized objects, visible expressions, scene context and embedded text."
                icon="image"
              />
            </Panel>
          ) : (
            <>
              <Panel title="Combined interpretation" subtitle="Reported only when independent evidence groups agree" className="hero-result">
                <div className="hero-result-main">
                  <ScoreRing value={result.combined.sufficient_evidence ? result.combined.confidence : 0} label={result.combined.sufficient_evidence ? 'agreement' : 'no consensus'} />
                  <div>
                    <div className="chip-row">
                      <Chip tone={chipToneFor(result.combined.label)}>{result.combined.label.replace(/_/g, ' ')}</Chip>
                      {result.combined.signal_groups.map((group) => <Chip key={group}>{group}</Chip>)}
                    </div>
                    <h2 className="result-title">{result.combined.sufficient_evidence ? result.combined.label : 'insufficient evidence'}</h2>
                    <p className="muted">{result.combined.note}</p>
                    <div className="chip-row">
                      {result.combined.basis.map((item) => <Chip key={item}>{item}</Chip>)}
                      {result.combined.conflicting_signals.map((item) => <Chip key={item} tone="warning">conflict: {item}</Chip>)}
                    </div>
                  </div>
                </div>
              </Panel>

              <Panel title="Detected objects" subtitle="COCO object detections with bounding boxes and detection confidence">
                {result.visual.labels.length ? (
                  <>
                    <div className="score-list compact">
                      {result.visual.labels.map((item, index) => (
                        <div className="object-row" key={`${item.label}-${index}`}>
                          <ConfidenceBar label={`${item.label} · [${item.box.x}, ${item.box.y}, ${item.box.width} × ${item.box.height}]`} value={item.confidence} />
                        </div>
                      ))}
                    </div>
                    <p className="muted">Detection threshold: {Math.round(result.visual.confidence_threshold * 100)}%. {result.visual.note}</p>
                  </>
                ) : (
                  <EmptyState title="No confident object detections" description="Weak classification guesses are not presented as confirmed objects." icon="layers" />
                )}
                {result.visual.weak_classification_labels.length > 0 && (
                  <>
                    <SectionLabel>Weak classification cross-check (not confirmed)</SectionLabel>
                    <div className="chip-row">
                      {result.visual.weak_classification_labels.slice(0, 6).map((item) => (
                        <Chip key={item.label}>{item.label} · {Math.round(item.confidence * 100)}%</Chip>
                      ))}
                    </div>
                  </>
                )}
              </Panel>

              <Panel title="Scene understanding" subtitle="Context inferred from localized objects, separated from raw classification">
                <h2 className="result-title">{result.scene.category}</h2>
                <p className="muted">{result.scene.description}</p>
                <SectionLabel>Supporting visual evidence</SectionLabel>
                <div className="chip-row">
                  {result.scene.evidence.length ? result.scene.evidence.map((item) => <Chip key={item}>{item}</Chip>) : <span className="muted">No reliable object evidence.</span>}
                </div>
                {result.scene.contextual_clues.length > 0 && (
                  <>
                    <SectionLabel>Contextual clues</SectionLabel>
                    <div className="chip-row">
                      {result.scene.contextual_clues.map((item) => <Chip key={item} tone="accent">{item}</Chip>)}
                    </div>
                  </>
                )}
              </Panel>

              <Panel title="Facial analysis" subtitle={`${result.facial.faces_detected} face${result.facial.faces_detected === 1 ? '' : 's'} detected with ${result.facial.detector}`}>
                {result.facial.faces_detected === 0 ? (
                  <EmptyState title="No faces detected" description="The image can still be analysed for objects, scene context and text." icon="shield" />
                ) : (
                  <div className="face-grid">
                    {result.facial.predictions.map((face) => (
                      <article className="face-card" key={`face-card-${face.face_id}`}>
                        <FaceThumb src={preview} box={face.box} dimensions={result.dimensions} />
                        <div className="face-card-head">
                          <strong>Face {face.face_id}</strong>
                          <Chip tone={chipToneFor(face.dominant_expression)}>{face.dominant_expression}</Chip>
                        </div>
                        <p className="muted">Box: {face.box.x}, {face.box.y} · {face.box.width} × {face.box.height}</p>
                        <div className="score-list compact">
                          {face.scores.slice(0, 4).map((score) => <ConfidenceBar key={score.label} label={score.label} value={score.confidence} />)}
                        </div>
                      </article>
                    ))}
                  </div>
                )}
                <p className="disclaimer"><Icon name="shield" size={14} /> {result.facial.note}</p>
              </Panel>

              <Panel title="Image sentiment" subtitle="Independent visual evidence only; not a calibrated classifier probability">
                <div className="inline-score">
                  <ScoreRing value={result.visual.sentiment.uncertain ? 0 : result.visual.sentiment.confidence} label={result.visual.sentiment.uncertain ? 'uncertain' : 'evidence strength'} />
                  <div>
                    <div className="chip-row">
                      <Chip tone={chipToneFor(result.visual.sentiment.label)}>{result.visual.sentiment.label}</Chip>
                      {result.visual.sentiment.uncertain && <Chip tone="warning">insufficient evidence</Chip>}
                    </div>
                    <p className="muted">{result.visual.sentiment.note}</p>
                  </div>
                </div>
                <SectionLabel>Supporting evidence</SectionLabel>
                <div className="chip-row">
                  {result.visual.sentiment.evidence.map((item) => <Chip key={item}>{item}</Chip>)}
                </div>
              </Panel>

              <Panel title="OCR analysis" subtitle={`OCR confidence and text sentiment from EasyOCR · ${result.ocr.status.replace(/_/g, ' ')}`}>
                <div className="chip-row">
                  {typeof result.ocr.average_confidence === 'number' && <Chip>average read confidence {Math.round(result.ocr.average_confidence * 100)}%</Chip>}
                  {result.ocr.segments.length > 0 && <Chip>{result.ocr.segments.length} text region{result.ocr.segments.length === 1 ? '' : 's'}</Chip>}
                </div>
                {result.ocr.text ? <pre className="ocr-text">{result.ocr.text}</pre> : <p className="muted">No readable text extracted.</p>}
                {result.ocr.error && <div className="alert alert-info">{result.ocr.error}</div>}
                {result.ocr.sentiment && (
                  <>
                    <div className="inline-score">
                      <ScoreRing value={result.ocr.sentiment.confidence} label="text sentiment confidence" />
                      <div className="score-list grow">
                        {result.ocr.sentiment.emotions.map((emotion) => <ConfidenceBar key={emotion.label} label={emotion.label} value={emotion.confidence} />)}
                      </div>
                    </div>
                    <SectionLabel>Text evidence</SectionLabel>
                    <div className="chip-row">
                      {activeContext.map(([key, item]) => <Chip key={key}>{item}</Chip>)}
                    </div>
                  </>
                )}
              </Panel>

              <Panel title="Evidence and limitations" subtitle={`Processed locally in ${result.processing_ms} ms`}>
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
