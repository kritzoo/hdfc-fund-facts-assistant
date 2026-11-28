import { useState } from 'react'
import Icon from './components/Icon.jsx'
import QuestionForm from './components/QuestionForm.jsx'
import ExampleQuestions from './components/ExampleQuestions.jsx'
import WelcomeNote from './components/WelcomeNote.jsx'
import LoadingCard from './components/LoadingCard.jsx'
import AnswerCard from './components/AnswerCard.jsx'
import StateCard from './components/StateCard.jsx'
import { copyText } from './utils.js'

// No secret belongs here. This is only the local backend address; it may be
// overridden with VITE_API_BASE_URL. Groq credentials stay in the Python .env
// file and are never sent to the browser.
const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/+$/, '')
const VISIBLE_STATUSES = new Set(['answer', 'refusal', 'clarify', 'insufficient', 'error'])
const NOT_APPLICABLE = 'Not applicable — no approved webpage fact was used.'
const DISCLAIMER = 'Facts-only. No investment advice.'

function localFailure(message) {
  return {
    status: 'error',
    question_display: '[withheld — request could not be checked safely]',
    answer: message,
    citation_url: '',
    citation_label: '',
    last_updated: NOT_APPLICABLE,
    disclaimer: DISCLAIMER,
    evidence: [],
  }
}

export default function App() {
  const [question, setQuestion] = useState('')
  const [lastQuestion, setLastQuestion] = useState('')
  const [phase, setPhase] = useState('welcome')
  const [result, setResult] = useState(null)
  const [inputError, setInputError] = useState('')
  const [copied, setCopied] = useState(false)

  async function ask(rawQuestion) {
    const text = String(rawQuestion || '').trim()
    if (!text) {
      setInputError('Please enter a question before submitting.')
      return
    }
    setInputError('')
    setQuestion(text)
    setLastQuestion(text)
    setCopied(false)
    setPhase('loading')

    try {
      const response = await fetch(`${API_BASE}/api/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: text }),
      })
      if (!response.ok) {
        setResult(localFailure(
          `The backend API returned status ${response.status}. Check the service and try again.`
        ))
        setPhase('error')
        return
      }
      const data = await response.json()
      setResult(data)
      setPhase(VISIBLE_STATUSES.has(data.status) ? data.status : 'error')
    } catch {
      setResult(localFailure(
        'Could not reach the backend API. Start the local backend or check the deployment, then try again.'
      ))
      setPhase('error')
    }
  }

  async function copyAnswer(text) {
    setCopied(await copyText(text))
  }

  function clearQuestion() {
    setQuestion('')
    setInputError('')
  }

  return (
    <div className="app-shell">
      <div className="aura" aria-hidden="true" />

      <header className="hero">
        <div className="hero-pill">
          <Icon name="shield" size={18} />
          <span>Independent RAG assistant · Five approved public pages</span>
        </div>
        <h1>A clearer way to understand fund facts.</h1>
        <p>
          Short, sourced answers about HDFC mutual fund schemes, grounded only in five
          approved public webpages.
        </p>
      </header>

      <main className="content">
        <QuestionForm
          question={question}
          onQuestionChange={setQuestion}
          onSubmit={ask}
          onClear={clearQuestion}
          loading={phase === 'loading'}
          inputError={inputError}
        />
        <ExampleQuestions onPick={ask} disabled={phase === 'loading'} />

        <section className="answer-region" aria-live="polite">
          {phase === 'welcome' && <WelcomeNote />}
          {phase === 'loading' && <LoadingCard />}
          {phase === 'answer' && result && (
            <AnswerCard
              result={result}
              onCopy={copyAnswer}
              copied={copied}
              onRetry={() => ask(lastQuestion)}
            />
          )}
          {['refusal', 'clarify', 'insufficient', 'error'].includes(phase) && result && (
            <StateCard status={phase} result={result} onRetry={() => ask(lastQuestion)} />
          )}
        </section>

        <footer className="site-footer">
          Independent educational project. Not affiliated with Groww or HDFC AMC.
        </footer>
      </main>
    </div>
  )
}
