import Icon from './Icon.jsx'
import RagPanel from './RagPanel.jsx'
import { isSafeUrl } from '../utils.js'

export default function AnswerCard({ result, onCopy, copied, onRetry }) {
  const citation = isSafeUrl(result.citation_url) ? result.citation_url : null
  const evidence = Array.isArray(result.evidence) ? result.evidence : []

  return (
    <article className="card answer-card">
      <header className="answer-header">
        <div className="asked-block">
          <span className="eyebrow">You asked</span>
          <h2 className="asked-question">{result.question_display}</h2>
        </div>
        <span className="status-badge">
          <Icon name="checkCircle" size={15} />
          Grounded answer
        </span>
      </header>

      <div className="answer-body">
        <div className="section-label">
          <span>Factual answer</span>
          <span className="label-dot" aria-hidden="true" />
          <span className="mono-note">
            {evidence.length} retrieved {evidence.length === 1 ? 'chunk' : 'chunks'}
          </span>
        </div>
        {/* React renders this as text. Model output is never injected as HTML. */}
        <p className="answer-text">{result.answer}</p>
      </div>

      <footer className="answer-footer">
        <div className="source-line">
          {citation && (
            <a
              className="citation-link"
              href={citation}
              target="_blank"
              rel="noopener noreferrer"
            >
              <Icon name="document" size={16} />
              <span>{result.citation_label}</span>
              <Icon name="external" size={14} />
            </a>
          )}
        </div>
        <div className="source-meta">
          <span>Last updated from sources: <strong>{result.last_updated}</strong></span>
          <div className="answer-actions">
            <button
              type="button"
              className="icon-button"
              onClick={() => onCopy(result.answer)}
              aria-label="Copy answer"
              title="Copy answer"
            >
              <Icon name={copied ? 'check' : 'copy'} size={18} />
            </button>
            <button
              type="button"
              className="text-button"
              onClick={onRetry}
              title="Ask this question again"
            >
              <Icon name="refresh" size={15} />
              Ask again
            </button>
          </div>
        </div>
        {copied && <p className="copy-note" role="status">Answer copied to clipboard.</p>}
        <p className="answer-disclaimer">
          <Icon name="shield" size={15} /> {result.disclaimer}
        </p>
      </footer>

      <RagPanel evidence={evidence} />
    </article>
  )
}
