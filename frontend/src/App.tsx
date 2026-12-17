import { useEffect, useState } from 'react'
import TextAnalysis from './TextAnalysis'

const MODALITIES = ['Text', 'Images', 'Audio', 'Video', 'Documents']

type Health = { status: string; app: string } | null

export default function App() {
  const [health, setHealth] = useState<Health>(null)
  const [error, setError] = useState('')
  const [page, setPage] = useState<'home' | 'text'>('home')

  useEffect(() => {
    fetch('/api/health')
      .then((response) => {
        if (!response.ok) throw new Error(`Backend returned ${response.status}`)
        return response.json() as Promise<Health>
      })
      .then(setHealth)
      .catch((cause: Error) => setError(cause.message))
  }, [])

  if (page === 'text') {
    return (
      <>
        <nav className="nav"><button type="button" onClick={() => setPage('home')}>← Home</button></nav>
        <TextAnalysis />
      </>
    )
  }

  return (
    <main className="app">
      <nav className="nav"><button type="button" onClick={() => setPage('text')}>Text Analysis →</button></nav>
      <section className="hero">
        <p className="eyebrow">Local AI workspace</p>
        <h1>Multimodal Sentiment &amp; Emotion Intelligence</h1>
        <p className="subtitle">
          Foundation interface for analysing text, images, audio, video, and documents.
        </p>
        <div className={`status ${health && !error ? 'ok' : 'down'}`}>
          {health && !error
            ? `Backend online: ${health.app}`
            : error
              ? `Backend unavailable: ${error}`
              : 'Checking backend...'}
        </div>
      </section>

      <section className="grid">
        {MODALITIES.map((modality) => (
          <article className="card" key={modality}>
            <h2>{modality}</h2>
            <p>{modality === 'Text' ? 'Live sentiment and emotion analysis available.' : 'Analysis pipeline planned for this modality.'}</p>
            <span className="tag">{modality === 'Text' ? 'Available' : 'Foundation stage'}</span>
          </article>
        ))}
      </section>

      <footer>FastAPI backend + React frontend + SQLite local storage</footer>
    </main>
  )
}
