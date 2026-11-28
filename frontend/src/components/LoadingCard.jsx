import Icon from './Icon.jsx'

export default function LoadingCard() {
  return (
    <div className="card loading-card" role="status" aria-live="polite">
      <div className="loading-head">
        <span className="loading-spinner"><Icon name="refresh" size={20} /></span>
        <div>
          <p className="loading-title">Checking the approved sources…</p>
          <p className="loading-subtitle">Retrieving evidence and preparing a cited answer.</p>
        </div>
      </div>
      <div className="skeleton-lines" aria-hidden="true">
        <span className="skeleton line-75" />
        <span className="skeleton line-100" />
        <span className="skeleton line-85" />
      </div>
      <div className="skeleton-chips" aria-hidden="true">
        <span className="skeleton block" />
        <span className="skeleton block" />
        <span className="skeleton block" />
      </div>
    </div>
  )
}
