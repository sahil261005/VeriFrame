import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Download } from 'lucide-react'
import { analysisService } from '../api'
import { useTitle } from '../useTitle'
import TeamReport, { Evidence } from './TeamReport'
import OldReport from './OldReport'
import Frames from './Frames'
import Timing from './Timing'
import Truth from './Truth'

const VERDICTS = {
  AI_GENERATED: ['AI-generated', 'fake', 'The evidence says this video was made by an AI video generator.'],
  FACE_SWAP: ['Face swap', 'fake', 'The evidence says a face in this video was swapped or changed.'],
  ALTERED: ['Altered', 'fake', 'The evidence says this footage was changed after it was recorded.'],
  AUTHENTIC: ['Authentic', 'real', 'The team found no convincing evidence that this video is fake.'],
  UNCERTAIN: ['Uncertain', 'unsure', 'The evidence is mixed or incomplete, so VeriFrame does not call it either way.'],
  // only in reports from before the agent team
  MANIPULATED: ['Manipulated', 'fake', 'The agents found strong evidence that this video is AI-generated or altered.'],
}

// the same limits as in backend/agents/judge.py. old reports had others
function Meter({ score, old }) {
  const [low, high] = old ? [30, 48] : [35, 70]
  return (
    <div className="meter" style={{ '--score': `${score}%` }}>
      <i /><b />
      <span style={{ width: `${low}%` }}>Real below {low}</span>
      <span style={{ width: `${high - low}%` }}>Uncertain</span>
      <span style={{ width: `${100 - high}%` }}>Fake from {high}</span>
    </div>
  )
}

// the server saves the time in UTC but does not say so
const dateOf = (time) => new Date(/Z|[+-]\d\d:\d\d$/.test(time) ? time : `${time}Z`)
const secondsOf = (time) => `${time.toFixed(time < 10 ? 1 : 0)} seconds`

function Message({ title, children }) {
  return (
    <main className="page">
      <div className="narrow">
        <h1>{title}</h1>
        <p>{children}</p>
        <Link to="/scan" className="button">Check another video</Link>
      </div>
    </main>
  )
}

export default function Report() {
  useTitle('Report')
  const { jobId } = useParams()
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState('')

  useEffect(() => {
    analysisService.getAnalysis(jobId).then(setData).catch((err) => setError(err.response
      ? 'It may belong to another account, or the link is incomplete.'
      : 'The server doesn’t answer. It may be waking up, load the page again in a minute.'))
  }, [jobId])

  const save = async () => {
    setSaving('Preparing the file')
    try {
      const blob = await analysisService.getPDFReport(jobId)
      const link = document.createElement('a')
      link.href = URL.createObjectURL(blob)
      link.download = `veriframe_report_${jobId}.${blob.type === 'text/html' ? 'html' : 'pdf'}`
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(link.href)
      setSaving('')
    } catch {
      setSaving('The file could not be made. Try again.')
    }
  }

  if (error) return <Message title="No report here">{error}</Message>
  if (!data) return <main className="page"><p className="narrow" role="status">Opening the report</p></main>
  if (data.status === 'failed') return <Message title="The check broke off">Something went wrong while the team was working. Upload the video again to start over.</Message>
  if (data.status !== 'completed') return <Message title="Still working">This check is not done yet. Load the page again in a few seconds.</Message>

  const report = data.report || {}, team = report.team, frames = data.thumbnails || []
  const video = report.video_metadata || {}, times = report.performance || {}
  const [label, tone, summary] = VERDICTS[data.final_verdict] || VERDICTS.UNCERTAIN
  const score = Math.round((data.confidence || 0) * 100)
  const quality = video.robustness_score ?? 1
  const facts = [
    ['Video', data.video_filename],
    ['Length', `${data.duration.toFixed(1)} seconds`],
    video.width && ['Size', `${video.width} × ${video.height}`],
    ['File quality', `${quality >= 0.8 ? 'High' : quality >= 0.5 ? 'Medium' : 'Low'}${quality < 0.8 ? ', small or squeezed files hide traces' : ''}`],
    ['Checked', dateOf(data.created_at).toLocaleDateString(undefined, { day: 'numeric', month: 'long', year: 'numeric' })],
    times.total_seconds != null && ['Took', secondsOf(times.total_seconds)],
  ].filter(Boolean)

  return (
    <main className="page report">
      <div className={`result ${tone}`}>
        <div>
          <h1>{label}</h1>
          <p className="score"><strong>{score}</strong> out of 100, where 100 is certainly fake</p>
          <Meter score={score} old={!team} />
          <p className="lead">{summary}</p>
          <div className="row">
            <button type="button" className="button" onClick={save} disabled={saving === 'Preparing the file'}><Download size={17} aria-hidden="true" /> Export report</button>
            <Link to="/scan" className="text-button">Check another video</Link>
          </div>
          {saving && <p role="status">{saving}</p>}
        </div>
        <div>
          {frames[0] && <img src={frames[0].image_b64} alt="First frame of the video" />}
          <dl className="plain-facts">{facts.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
        </div>
      </div>

      {Boolean(data.is_partial_analysis) && <p className="problem">Not every agent could finish, so this verdict rests on the others.</p>}
      {team?.evidence.length > 0 && <Evidence evidence={team.evidence} scores={team.scores} />}
      {team ? <TeamReport team={team} /> : <OldReport breakdown={report.agent_breakdown} />}
      <Frames frames={frames} notes={report.frame_level_details || {}} />
      <Timing times={times} />
      <Truth jobId={jobId} saved={report.truth} />
    </main>
  )
}
