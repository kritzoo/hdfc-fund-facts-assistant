import Icon from './Icon.jsx'

export default function QuestionForm({
  question,
  onQuestionChange,
  onSubmit,
  onClear,
  loading,
  inputError,
}) {
  return (
    <form
      className="search-card"
      role="search"
      onSubmit={(event) => {
        event.preventDefault()
        onSubmit(question)
      }}
    >
      <div className="search-row">
        <span className="search-icon"><Icon name="search" size={24} /></span>
        <label className="sr-only" htmlFor="question-input">Your question about fund facts</label>
        <input
          id="question-input"
          type="text"
          autoComplete="off"
          value={question}
          onChange={(event) => onQuestionChange(event.target.value)}
          placeholder="Ask about expense ratios, SIPs, exit loads..."
          aria-describedby="search-guidance"
          disabled={loading}
        />
        <div className="search-actions">
          <button
            type="button"
            className="icon-button clear-button"
            onClick={onClear}
            aria-label="Clear question"
            title="Clear question"
            disabled={loading || question.length === 0}
          >
            <Icon name="close" size={18} />
          </button>
          <button
            type="submit"
            className="submit-button"
            aria-label="Submit question"
            title="Submit question"
            disabled={loading}
          >
            <Icon name="arrow" size={20} />
          </button>
        </div>
      </div>
      <div className="search-guidance" id="search-guidance">
        <span className="guidance-ok"><Icon name="shield" size={15} /> Facts-only. No investment advice.</span>
        <span className="guidance-muted"><Icon name="lock" size={14} /> Do not enter personal, account, or PAN identifiers.</span>
      </div>
      {inputError && <p className="input-error" role="alert">{inputError}</p>}
    </form>
  )
}
