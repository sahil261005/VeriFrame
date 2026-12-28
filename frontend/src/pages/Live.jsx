import { lazy, useEffect, useRef } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import ThreeD from '../three/ThreeD'
import { STAGES, useRun } from './useRun'
import { useTitle } from '../useTitle'

const TeamGraph = lazy(() => import('../three/TeamGraph'))

const names = Object.fromEntries(STAGES.map(({ key, name }) => [key, name]))

const TOOLS = {
  zoom: 'Zooms in',
  zoom_face: 'Zooms in on the face',
  consecutive_frames: 'Compares neighbouring frames',
  measure_motion: 'Measures motion',
  measure_noise: 'Measures noise',
}
// some words are for the program and not for the reader: "Completed." and the names of the tools
const clean = (message) => message
  .replace(/^Completed\.\s*/, '')
  .replace(/^Uses (\w+) at ([\d.]+) s ?(.*)/, (_, tool, time, area) => `${TOOLS[tool] || tool} at ${Number(time).toFixed(1)} s${area && `, ${area}`}`)

const PROBLEMS = {
  failed: ['The check broke off', 'Something went wrong while the team was working. Upload the video again to start over.'],
  missing: ['This check does not exist', 'It may belong to another account, or the link is incomplete.'],
}

export default function Live() {
  useTitle('The team is working')
  const { jobId } = useParams()
  const navigate = useNavigate()
  const { events, states, seconds, percent, status } = useRun(jobId)
  const log = useRef()

  const working = STAGES.filter(({ key }) => states[key] === 'working')
  // the specialist that the skeptic sent back
  const again = events.findLast((e) => e.message.startsWith('Second look'))?.key

  useEffect(() => { log.current?.scrollTo({ top: log.current.scrollHeight, behavior: 'smooth' }) }, [events])

  const done = percent >= 100
  useEffect(() => {
    if (!done) return
    const id = setTimeout(() => navigate(`/analysis/${jobId}`, { replace: true }), 900)
    return () => clearTimeout(id)
  }, [done, jobId, navigate])

  if (PROBLEMS[status]) {
    const [title, text] = PROBLEMS[status]
    return (
      <main className="page">
        <div className="narrow" role="alert">
          <h1>{title}</h1>
          <p>{text}</p>
          <button type="button" className="button" onClick={() => navigate('/scan', { replace: true })}>Upload another video</button>
        </div>
      </main>
    )
  }

  return (
    <main className="page live">
      <div>
        <h1>{status === 'completed' ? 'The judge has decided' : 'The team is working'}</h1>
        <div className="progress" role="progressbar" aria-valuenow={Math.floor(percent)} aria-valuemin={0} aria-valuemax={100} aria-label="Progress">
          <strong>{Math.floor(percent)}%</strong>
          <i style={{ '--value': percent / 100 }} />
        </div>
        <p className="now">
          {status === 'completed' ? 'Opening the report' : working.length ? `Working now: ${working.map((s) => s.name).join(', ')}` : 'Handing over to the next agent'}
        </p>
        <ThreeD className="graph"><TeamGraph states={states} again={again} /></ThreeD>
        <p>{Math.floor(seconds)} seconds so far. Most videos take about a minute.</p>
      </div>
      <ol className="talk" ref={log} role="log">
        {events.map(({ key, message, t }) => (
          <li key={`${key}${t}${message}`} className={message.startsWith('Completed') ? 'answer' : ''} style={{ '--color': `var(--${key})` }}>
            <strong>{names[key]}</strong> <time>{t.toFixed(0)} s</time>
            <p>{clean(message)}</p>
          </li>
        ))}
      </ol>
    </main>
  )
}
