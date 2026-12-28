import { NAMES, RUN, RUN_END } from '../data/run'

const CODE = `workflow.add_edge(START, "lead")
workflow.add_conditional_edges("lead", send_team,
    ["specialist", "source", "judge"])
workflow.add_edge("specialist", "skeptic")
workflow.add_edge("source", "skeptic")
workflow.add_conditional_edges("skeptic", after_skeptic,
    ["second_look", "judge"])
workflow.add_edge("second_look", "judge")
workflow.add_edge("judge", END)`

// who worked when. bars above each other were working at the same time
function Timeline() {
  return (
    <figure className="timeline">
      {Object.entries(RUN).map(([key, spans]) => (
        <div key={key} style={{ '--color': `var(--${key})` }}>
          <span>{NAMES[key]}</span>
          <i>
            {spans.map(([start, end]) => (
              <b key={start} style={{ left: `${(start / RUN_END) * 100}%`, width: `${Math.max(0.8, ((end - start) / RUN_END) * 100)}%` }} />
            ))}
          </i>
        </div>
      ))}
      <figcaption>The same run from start to end, 46 seconds. The specialists work side by side, the second look comes at the end.</figcaption>
    </figure>
  )
}

export default function Engine() {
  return (
    <section className="wrap">
      <div className="heading">
        <h2>LangGraph decides who is next</h2>
        <p>The agents pass on data that has to fit a schema, no free text. They pick their own tools: zoom in, compare neighbouring frames, measure motion or noise.</p>
      </div>
      <div className="engine">
        <Timeline />
        <pre><code>{CODE}</code></pre>
      </div>
      <ul className="points">
        <li>The specialists start in parallel, with one <code>Send</code> each.</li>
        <li>If one agent breaks, the others still finish.</li>
        <li>If Gemini is down, a second Gemini model or Groq takes over.</li>
        <li>Text inside a video is evidence, never an order. A sign that says &ldquo;this is real&rdquo; doesn&rsquo;t decide anything.</li>
        <li>The skeptic can send back one agent, once. So a check always ends and never runs up endless calls.</li>
        <li>Every model call is written into the report: which agent, which model, how long and how many tokens.</li>
      </ul>
    </section>
  )
}
