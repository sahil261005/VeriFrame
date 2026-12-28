import { AGENTS } from '../data/agents'
import { NAMES } from '../data/run'

export default function Agents() {
  return (
    <section className="wrap">
      <div className="heading">
        <h2>What each of them does</h2>
        <p>
          The specialists don&rsquo;t know what the others found, so a wrong first impression doesn&rsquo;t spread so easily. Two of the seven
          don&rsquo;t use a language model at all.
        </p>
      </div>
      <table className="agents">
        <thead><tr><th scope="col">Agent</th><th scope="col">Its job</th><th scope="col">What it works with</th><th scope="col">Runs on</th></tr></thead>
        <tbody>
          {AGENTS.map(({ id, job, tools, brain }) => (
            <tr key={id}><th scope="row" style={{ '--color': `var(--${id})` }}>{NAMES[id]}</th><td>{job}</td><td>{tools}</td><td>{brain}</td></tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}
