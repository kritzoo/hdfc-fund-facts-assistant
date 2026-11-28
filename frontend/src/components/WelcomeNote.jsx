import Icon from './Icon.jsx'

export default function WelcomeNote() {
  return (
    <div className="card welcome-card">
      <span className="welcome-icon"><Icon name="emblem" size={26} /></span>
      <div>
        <h2>Ask a factual question to begin</h2>
        <p>
          Answers are grounded only in five approved public webpages. Each response shows
          one source link, its saved update time, and the retrieved evidence used to build it.
        </p>
      </div>
    </div>
  )
}
