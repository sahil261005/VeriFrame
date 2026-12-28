import { FRAMES, NAMES } from '../data/run'

const USES = [
  ['lead', '6 frames, spread over the whole clip'],
  ['generation', '4 frames in full detail, for the model I trained'],
  ['face', '3 frames that show a face'],
  ['motion', '3 times 8 neighbouring frames'],
]

export default function Frames() {
  return (
    <section className="wrap">
      <div className="heading">
        <h2>They don&rsquo;t need all 240 frames</h2>
        <p>
          Most frames say the same thing twice, so every agent takes only a few. My model used to check 16 frames. With 4 the
          team did just as well on 114 practice clips. Together with a few other savings, a 13-second video now needs 4.4 seconds of computing instead of 10.5.
        </p>
      </div>
      <ol className="strip">
        {Object.entries(FRAMES).map(([frame, agents]) => (
          <li key={frame}>
            <img src={`/film/frame_${frame}.webp`} alt="" width="480" height="270" loading="lazy" />
            <span>{(frame / 24).toFixed(1)} s</span>
            <div>{agents.map((name) => <i key={name} title={NAMES[name]} style={{ background: `var(--${name})` }} />)}</div>
          </li>
        ))}
      </ol>
      <ul className="legend">
        {USES.map(([name, text]) => <li key={name} style={{ '--color': `var(--${name})` }}><strong>{NAMES[name]}</strong> {text}</li>)}
      </ul>
    </section>
  )
}
