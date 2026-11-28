import { useState } from 'react'
import Icon from './Icon.jsx'

// Shows only the real evidence rows returned by the backend. Nothing here is
// generated in the browser: no invented chunk IDs, document names or scores.
export default function RagPanel({ evidence }) {
  const [open, setOpen] = useState(false)
  if (!Array.isArray(evidence) || evidence.length === 0) return null

  return (
    <section className="rag-panel">
      <button
        type="button"
        className="rag-toggle"
        aria-expanded={open}
        aria-controls="rag-content"
        onClick={() => setOpen((value) => !value)}
      >
        <span className="rag-toggle-title">
          <Icon name="hub" size={20} />
          How this answer was found
        </span>
        <span className="rag-toggle-meta">
          <span className="rag-count">{evidence.length} retrieved chunks</span>
          <Icon name="chevron" size={18} className={open ? 'chevron is-open' : 'chevron'} />
        </span>
      </button>

      {open && (
        <div className="rag-content" id="rag-content">
          <p className="ranking-note">
            Vector distance is a <strong>ranking measurement</strong> from ChromaDB, not a
            confidence percentage. A lower distance means a closer match in vector space.
          </p>
          <div className="chunk-list">
            {evidence.map((row) => (
              <article className="chunk-card" key={`${row.rank}-${row.chunk_id}`}>
                <div className="chunk-head">
                  <span className="rank-chip">Rank {row.rank}</span>
                  <code>{row.chunk_id}</code>
                  <code>{row.source_id}</code>
                </div>
                <p className="chunk-origin">
                  {row.scheme_name}{row.section ? ` · ${row.section}` : ''}
                </p>
                <p className="chunk-distance">
                  Ranking distance:{' '}
                  <code>
                    {row.distance === null || row.distance === undefined
                      ? 'unavailable'
                      : Number(row.distance).toFixed(6)}
                  </code>{' '}
                  <span>(ranking only, not confidence)</span>
                </p>
                <pre className="chunk-text">{row.text}</pre>
              </article>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}
