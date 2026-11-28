// Question prompts only. No financial facts live in the frontend.
const EXAMPLES = [
  'What is the lock-in period for HDFC ELSS?',
  'What is the minimum SIP for HDFC Large Cap Fund?',
  'What is the exit load for HDFC Flexi Cap?',
]

export default function ExampleQuestions({ onPick, disabled }) {
  return (
    <section className="examples" aria-label="Example questions">
      <div className="examples-heading">
        <span>Frequently queried facts</span>
        <span className="examples-hint">Click to ask</span>
      </div>
      <div className="example-grid">
        {EXAMPLES.map((example) => (
          <button
            key={example}
            type="button"
            className="example-button"
            onClick={() => onPick(example)}
            disabled={disabled}
          >
            <span className="example-dot" aria-hidden="true" />
            <span className="example-text">{example}</span>
            <IconArrow />
          </button>
        ))}
      </div>
    </section>
  )
}

function IconArrow() {
  return (
    <svg
      className="example-arrow"
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M7 17 17 7M9 7h8v8" />
    </svg>
  )
}
