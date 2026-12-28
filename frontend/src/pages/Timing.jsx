import { Section } from './TeamReport'
import { NAMES } from '../data/run'

// names from old reports are here too
const LABELS = {
  extract: 'Reading the video', ...NAMES,
  cv_parallel: 'Vision agents', generative: 'AI-video model', llm: 'Language model', reflection: 'Reflection', router: 'Router', synthesis: 'Summary',
}

export default function Timing({ times }) {
  const stages = [['extract', times.extract_seconds], ...Object.entries(times.stage_seconds || {})].filter(([, s]) => s >= 0.05)
  if (!stages.length) return null
  const longest = Math.max(...stages.map(([, s]) => s))
  const tokens = ((times.llm_input_tokens || 0) + (times.llm_output_tokens || 0)) / 1000
  return (
    <Section title="How long it took" text="The specialists work at the same time, so the single times add up to more than the whole.">
      <div className="times">
        {stages.map(([key, seconds]) => (
          <div key={key} style={{ '--color': NAMES[key] ? `var(--${key})` : 'var(--soft)' }}>
            <span>{LABELS[key] || key}</span>
            <i><b style={{ width: `${(seconds / longest) * 100}%` }} /></i>
            <strong>{seconds.toFixed(1)} s</strong>
          </div>
        ))}
      </div>
      {times.llm_calls > 0 && (
        <p className="note">
          {times.llm_calls} language model call{times.llm_calls > 1 ? 's' : ''}, {tokens.toFixed(1)} thousand tokens
          {times.llm_cost_usd != null && `, $${times.llm_cost_usd.toFixed(4)}`}.
        </p>
      )}
      {times.calls?.length > 0 && (
        <details className="calls">
          <summary>Show every call</summary>
          <table>
            <thead><tr><th>Agent</th><th>Model</th><th>Time</th><th>Tokens</th></tr></thead>
            <tbody>
              {times.calls.map((call, i) => (
                <tr key={i}>
                  <td>{LABELS[call.agent] || call.agent}</td><td>{call.model}</td><td>{call.seconds.toFixed(1)} s</td>
                  <td>{call.error || call.tokens.toLocaleString('en')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </Section>
  )
}
