import Icon from './Icon.jsx'
import { isSafeUrl } from '../utils.js'

// Non-answer states are driven entirely by the backend `status` value.
// No financial facts, error codes or claims are invented here.
const VIEW = {
  refusal: { icon: 'alert', title: 'Outside the facts-only scope', tone: 'warn' },
  clarify: { icon: 'hub', title: 'Please name one approved scheme', tone: 'info' },
  insufficient: { icon: 'searchOff', title: 'Not verified in the approved sources', tone: 'info' },
  error: { icon: 'cloudOff', title: 'Could not complete the request', tone: 'error' },
}

export default function StateCard({ status, result, onRetry }) {
  const view = VIEW[status] || VIEW.error
  const citation = isSafeUrl(result.citation_url) ? result.citation_url : null

  return (
    <article className={`card state-card tone-${view.tone}`}>
      <div className="state-head">
        <span className="state-icon"><Icon name={view.icon} size={22} /></span>
        <h2 className="state-title">{view.title}</h2>
      </div>
      <p className="state-message">{result.answer}</p>
      {result.question_display && (
        <p className="state-question">Question shown: {result.question_display}</p>
      )}
      <div className="state-footer">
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
        <span>Last updated from sources: {result.last_updated}</span>
        <button type="button" className="retry-button" onClick={onRetry}>
          <Icon name="refresh" size={16} />
          Retry question
        </button>
      </div>
      <p className="answer-disclaimer">
        <Icon name="shield" size={15} /> {result.disclaimer}
      </p>
    </article>
  )
}
