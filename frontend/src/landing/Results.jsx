import { TEST } from '../data/results'

const TOGETHER = [['The whole team', 0.93], ['My model alone', 0.9], ['Gemini alone', 0.83]]

const squares = ({ fake, unsure, real }, order) => order.flatMap((answer) => Array({ fake, unsure, real }[answer]).fill(answer))

export default function Results() {
  return (
    <section id="results" className="wrap">
      <div className="heading">
        <h2>How often it gets it right</h2>
        <p>
          I tested it on 86 videos that the team hadn&rsquo;t been tuned on. Every square is one video. When the team says a video is
          AI-made, it is right 91% of the time.
        </p>
      </div>
      <div className="tests">
        {TEST.map((test) => (
          <figure key={test.name}>
            <h3>{test.total} {test.name === 'Real' ? 'real videos' : 'AI-made videos'}</h3>
            <div className="squares" aria-hidden="true">
              {squares(test, test.name === 'Real' ? ['real', 'unsure', 'fake'] : ['fake', 'unsure', 'real']).map((answer, i) => <i key={i} className={answer} />)}
            </div>
            <figcaption>{test.text}</figcaption>
          </figure>
        ))}
      </div>
      <ul className="legend">
        <li style={{ '--color': 'var(--fake)' }}>the team said AI</li>
        <li style={{ '--color': 'var(--unsure)' }}>not sure</li>
        <li style={{ '--color': 'var(--real)' }}>the team said real</li>
      </ul>
      <div className="split">
        <div>
          <h3>Together they are better than alone</h3>
          <p className="note">
            The bars show the AUC on the same 86 videos. An empty bar would be guessing, a full one would be perfect. All of
            this was measured with an earlier version of the team and of my model. The next test is planned on 102 new videos.
          </p>
        </div>
        <ul className="together">
          {TOGETHER.map(([name, auc]) => <li key={name}><span>{name}</span><i><b style={{ width: `${(auc - 0.5) * 200}%` }} /></i><strong>{auc.toFixed(2)}</strong></li>)}
        </ul>
      </div>
    </section>
  )
}
