import { lazy, useCallback, useState } from 'react'
import { Link } from 'react-router-dom'
import ThreeD from '../three/ThreeD'

const VideoBlock = lazy(() => import('../three/VideoBlock'))

// what they said about this clip in the recorded run, see data/run.js
const VOTES = [
  ['Face', 'face', 0.1],
  ['Generation', 'generation', 0.52],
  ['My model', 'generation', 0.83],
  ['Motion', 'motion', 0.85],
  ['Judge', 'judge', 0.91],
]

// the animation shows which frames each of them looked at in that run
const SHOW = [
  { text: 'Ten seconds of video. Would you trust it?' },
  { text: 'It’s a stack of 240 frames. Every twelfth is shown.' },
  { who: 'lead', text: 'The lead investigator looks at 6 frames.' },
  { who: 'face', vote: 'Face', text: 'The face specialist zooms in on 3.' },
  { who: 'generation', vote: 'My model', text: 'The model I trained scores 4.' },
  { who: 'motion', vote: 'Motion', text: 'The motion specialist checks 3 spots.' },
]

const INSIDE = [
  ['Orchestration', 'LangGraph runs the specialists in parallel. A skeptic can send one back for a second look.'],
  ['Vision model', 'A ViT-S with 22 million weights, fine-tuned by distillation, shrunk to a 23 MB ONNX file. It got 211 of 251 test videos right.'],
  ['Measurements', 'Optical flow, film grain, a face-swap model and signed C2PA labels back up what the agents claim.'],
  ['Test result', 'AUC 0.93 on 86 videos. When it says a video is AI-made, it is right 91% of the time.'],
]

export default function Hero() {
  const [guess, setGuess] = useState('')
  const [step, setStep] = useState(0)
  const next = useCallback(() => setStep((now) => (now + 1) % SHOW.length), [])
  const { who, vote, text } = SHOW[step]
  return (
    <section className="hero wrap">
      <div className="hero-text">
        <h1>Multi-agent forensics for AI video</h1>
        <p className="lead">
          Seven LangGraph agents and a vision transformer I fine-tuned check a video for AI generation, face swaps and edits.
        </p>
        <p>
          Every specialist gets its own question and its own tools: single frames, movement, faces, sound and file data. A
          judge with fixed rules turns their evidence into a score from 0 to 100, and the report shows who said what and why.
        </p>
        <div className="row">
          <Link to="/scan" className="button">Check a video</Link>
          <a href="#model" className="text-button">How I trained the model</a>
        </div>
      </div>

      <div className="hero-block">
        <figure>
          <ThreeD flat={<img src="/film/poster.webp" alt="" />}><VideoBlock step={step} who={who} onNext={next} /></ThreeD>
          <figcaption>{text}</figcaption>
        </figure>
        <div className="guess" role="status">
          {guess ? (
            <p>
              <strong>{guess === 'ai' ? 'Right, she doesn’t exist.' : 'She doesn’t exist.'}</strong> I made this clip with Google&rsquo;s
              video AI and removed its AI label. The team still gave it 91 out of 100. <a href="#team">See how</a>
            </p>
          ) : (
            <>
              <h2>Is this video real?</h2>
              <button type="button" className="button small" onClick={() => setGuess('real')}>It&rsquo;s real</button>
              <button type="button" className="button small" onClick={() => setGuess('ai')}>It&rsquo;s AI-made</button>
            </>
          )}
        </div>
        <ul className="votes" aria-label="How sure each of them is that the clip is fake">
          {VOTES.map(([name, color, value]) => (
            <li key={name} className={name === vote ? 'now' : ''} style={{ '--color': `var(--${color})` }}>
              <span>{name}</span>
              <strong>{guess ? value.toFixed(2) : <span aria-label="guess first">?</span>}</strong>
              <i><b style={{ width: guess ? `${value * 100}%` : 0 }} /></i>
            </li>
          ))}
        </ul>
      </div>

      <dl className="inside">
        {INSIDE.map(([name, text]) => <div key={name}><dt>{name}</dt><dd>{text}</dd></div>)}
      </dl>
    </section>
  )
}
