import { useState } from 'react'
import { EVIDENCE, scoreOf, verdictOf } from '../data/run'

export default function Judge() {
  const [off, setOff] = useState([])
  const points = EVIDENCE.filter((e) => !off.includes(e.id)).reduce((sum, e) => sum + e.points, 0)
  const score = scoreOf(points)
  const verdict = verdictOf(score)
  const toggle = (id) => setOff((list) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id]))
  return (
    <section className="wrap split">
      <div>
        <h2>The judge only adds up points</h2>
        <p>
          Every agent can add points for fake or for real, and every agent has a limit. From 70 on, the video counts as
          fake. Below 35 it counts as real. In between the judge says it isn&rsquo;t sure.
        </p>
        <p>Take somebody out and see what happens to the verdict.</p>
      </div>
      <div className="judge">
        <div className={`verdict ${verdict === 'Uncertain' ? 'unsure' : 'fake'}`} aria-live="polite">
          <strong>{Math.round(score * 100)}</strong>
          <span>{verdict}</span>
        </div>
        <div className="scale" aria-hidden="true">
          <b style={{ left: `${score * 100}%` }} />
          <span>0</span><span>real below 35</span><span>fake from 70</span><span>100</span>
        </div>
        {EVIDENCE.map(({ id, name, points: p, color }) => (
          <label key={id} style={{ '--color': `var(--${color})` }}>
            <input type="checkbox" checked={!off.includes(id)} onChange={() => toggle(id)} />
            <span>{name}</span>
            <strong>+{p.toFixed(2)}</strong>
          </label>
        ))}
      </div>
    </section>
  )
}
