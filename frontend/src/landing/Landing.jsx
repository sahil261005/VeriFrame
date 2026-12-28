import { Link } from 'react-router-dom'
import Hero from './Hero'
import Verdicts from './Verdicts'
import Team from './Team'
import Agents from './Agents'
import Judge from './Judge'
import Model from './Model'
import Engine from './Engine'
import Frames from './Frames'
import Results from './Results'
import Questions from './Questions'
import { CLIP_CREDITS } from '../data/credits'
import { useTitle } from '../useTitle'
import './landing.css'

const BUILT_WITH = [
  ['Agents', 'LangGraph, Gemini, Groq'],
  ['Vision models', 'PyTorch, timm, ONNX Runtime, OpenCV'],
  ['Server', 'FastAPI, Supabase, live events'],
  ['Website', 'React, three.js'],
]

export default function Landing() {
  useTitle('Multi-agent forensics for AI video')
  return (
    <>
      <main className="landing">
        <Hero />
        <Verdicts />
        <Team />
        <Agents />
        <Judge />
        <Model />
        <Engine />
        <Frames />
        <Results />
        <Questions />
        <section className="wrap try">
          <h2>Try it with your own video</h2>
          <p>Up to 30 seconds and 50 MB. You see every agent at work and get the full report.</p>
          <Link to="/scan" className="button">Check a video</Link>
        </section>
      </main>
      <footer className="wrap">
        <div>
          <p>Built by Sahil Pawar. <a href="https://github.com/sahil261005/VeriFrame">Read the code on GitHub</a></p>
          <details>
            <summary>Where the clips on this page come from</summary>
            <ul>
              {CLIP_CREDITS.map(({ title, by, licence: [name, url] }) => (
                <li key={title}>{title} by {by}, <a href={url}>{name}</a></li>
              ))}
            </ul>
          </details>
        </div>
        <dl>{BUILT_WITH.map(([a, b]) => <div key={a}><dt>{a}</dt><dd>{b}</dd></div>)}</dl>
      </footer>
    </>
  )
}
