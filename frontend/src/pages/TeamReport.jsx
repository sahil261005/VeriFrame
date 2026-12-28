import Reading from '../Reading'
import { NAMES } from '../data/run'
import { agentOf } from '../colors'

const KINDS = { ai_generated: 'AI-generated', face_swap: 'Face swap', altered: 'Altered' }
const TOOLS = {
  watch_video: 'watched the video with sound', zoom: 'zoomed in', zoom_face: 'zoomed in on the face', consecutive_frames: 'compared neighbouring frames',
  measure_motion: 'measured motion', measure_noise: 'measured noise',
}
const SUPPORT = { solid: 'finds this solid', weak: 'finds this weak', unsupported: 'sees no support for this' }

export function Section({ title, text, children }) {
  return (
    <section className="part">
      <div>
        <h2>{title}</h2>
        {text && <p>{text}</p>}
      </div>
      <div>{children}</div>
    </section>
  )
}

// bars go left for real and right for fake, so the sides carry the meaning and not only the colours
export function Evidence({ evidence, scores = {} }) {
  const most = Math.max(2, ...evidence.map((e) => Math.abs(e.points)))
  return (
    <Section title="What the judge added up" text="Every agent can add points for fake or for real. Fixed rules turn the sum into the score, no language model is involved.">
      <div className="evidence">
        <p className="sides"><span>speaks for real</span><span>speaks for fake</span></p>
        {evidence.map((e) => (
          <div key={e.source} style={{ '--color': `var(--${agentOf(e.source)})` }}>
            <strong>{e.source}</strong>
            <span className="bar"><i style={{ width: `${(Math.abs(e.points) / most) * 50}%`, [e.points < 0 ? 'right' : 'left']: '50%' }} /></span>
            <b>{e.points < 0 ? '−' : '+'}{Math.abs(e.points).toFixed(2)}</b>
            <p>{e.detail}</p>
          </div>
        ))}
      </div>
      {Object.keys(scores).length > 0 && (
        <p className="note">
          The judge asks three questions and the strongest one decides:{' '}
          {Object.entries(scores).map(([kind, score]) => `${KINDS[kind]} ${Math.round(score * 100)}`).join(', ')} out of 100.
        </p>
      )}
    </Section>
  )
}

function Agent({ name, title = NAMES[name], question, children }) {
  return (
    <article className="agent-said" style={{ '--color': `var(--${name})` }}>
      <h3>{title}</h3>
      {question && <p>{question}</p>}
      {children}
    </article>
  )
}

function Specialist({ name, finding, review }) {
  const { opinion, first_opinion: first, measurement, second_look: again, tools = [] } = finding
  const used = [...new Set(tools)].map((tool) => TOOLS[tool] || tool)
  return (
    <Agent name={name} question={finding.question}>
      <blockquote>{opinion ? opinion.summary : 'No language model was reachable, so there is no opinion.'}</blockquote>
      {first ? (
        <>
          <Reading label="First look" value={first.fake_score} />
          <Reading label="Second look" value={opinion.second_score} />
        </>
      ) : opinion && <Reading label="Opinion" value={opinion.fake_score} />}
      {measurement && <p><strong>{measurement.name}:</strong> {measurement.text}</p>}
      {used.length > 0 && <p><strong>Tools:</strong> {used.join(', ')}</p>}
      {review && <p style={{ '--color': 'var(--skeptic)' }} className="review"><strong>The skeptic {SUPPORT[review.support]}:</strong> {review.reason}</p>}
      {again && <p style={{ '--color': 'var(--skeptic)' }} className="review"><strong>Sent back with the question:</strong> {again}</p>}
    </Agent>
  )
}

export default function TeamReport({ team }) {
  const { lead, findings, skeptic = {} } = team
  const reviews = Object.fromEntries((skeptic.reviews || []).map((review) => [review.specialist, review]))
  const sent = ['generation', 'face', 'motion'].filter((name) => findings[name])
  return (
    <Section title="What the team said" text={sent.length ? 'In the agents’ own words. The specialists worked at the same time and didn’t see each other’s answers.' : 'The signed label settled this case, so nobody else had to look.'}>
      <Agent name="lead"><blockquote>{lead.first_impression}</blockquote></Agent>
      {sent.map((name) => (
        <Specialist key={name} name={name} finding={findings[name]} review={reviews[name]} />
      ))}
      {findings.source && <Agent name="source"><blockquote>{findings.source.summary}</blockquote></Agent>}
      {skeptic.summary && <Agent name="skeptic"><blockquote>{skeptic.summary}</blockquote></Agent>}
    </Section>
  )
}
