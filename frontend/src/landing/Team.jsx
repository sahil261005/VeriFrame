import { lazy, useState } from 'react'
import Reading from '../Reading'
import ThreeD from '../three/ThreeD'
import { NAMES, STEPS } from '../data/run'

const TeamGraph = lazy(() => import('../three/TeamGraph'))

export default function Team() {
  const [step, setStep] = useState(0)
  const { who, title = NAMES[who], again, role, quote, readings = [], note } = STEPS[step]
  const states = Object.fromEntries(Object.keys(NAMES).map((name) => [name, name === who ? 'working' : 'completed']))
  const pick = (name) => setStep(STEPS.findIndex((s) => s.who === name))
  return (
    <section id="team" className="wrap">
      <div className="heading">
        <h2>Seven agents work on one video</h2>
        <p>
          A lead splits up the work and four agents look at the same time. A skeptic questions what they claim, and a judge
          adds up what is left. Go through one real run on the clip above.
        </p>
      </div>
      <div className="team">
        <ThreeD className="graph" flat={<div className="flat-agents">{Object.entries(NAMES).map(([key, name]) => <button key={key} type="button" aria-pressed={key === who} onClick={() => pick(key)}>{name}</button>)}</div>}>
          <TeamGraph states={states} again={again} onPick={pick} />
        </ThreeD>
        <article className="said" style={{ '--color': `var(--${who})` }} aria-live="polite">
          <h3>{title}</h3>
          <p>{role}</p>
          {quote && <blockquote>&ldquo;{quote}&rdquo;</blockquote>}
          {readings.map(([label, value]) => <Reading key={label} label={label} value={value} />)}
          {note && <p>{note}</p>}
          <div className="row">
            <button type="button" className="button" onClick={() => setStep((step + 1) % STEPS.length)}>{step === STEPS.length - 1 ? 'Start again' : 'Next step'}</button>
            <span>Step {step + 1} of {STEPS.length}</span>
          </div>
        </article>
      </div>
    </section>
  )
}
