import { useEffect, useRef, useState } from 'react'
import { analysisService } from '../api'
import { NAMES } from '../data/run'

// stages in graph order. rank is the order in the graph and the specialists share one since they run at the same time.
// weight is how much of the progress a stage gets and tau is how fast it creeps while the stage runs, in seconds
export const STAGES = [
  { key: 'frames', name: 'Reading the video', rank: 0, weight: 10, tau: 3 },
  { key: 'lead', name: NAMES.lead, rank: 1, weight: 12, tau: 3 },
  { key: 'source', name: NAMES.source, rank: 2, weight: 5, tau: 1 },
  { key: 'face', name: NAMES.face, rank: 2, weight: 14, tau: 6 },
  { key: 'generation', name: NAMES.generation, rank: 2, weight: 24, tau: 6 },
  { key: 'motion', name: NAMES.motion, rank: 2, weight: 14, tau: 6 },
  { key: 'skeptic', name: NAMES.skeptic, rank: 3, weight: 14, tau: 3 },
  { key: 'judge', name: NAMES.judge, rank: 4, weight: 7, tau: 1 },
]
const keyOf = Object.fromEntries(STAGES.map((stage) => [stage.name, stage.key]))

// every agent says "Completed", "Skipped" or "Failed" when its done, so its last message tells the state.
// thats also why a specialist is working again when the skeptic sends it back
const finished = (message) => (message.match(/^(completed|skipped|failed)/i) || [''])[0].toLowerCase()

function readStates(events, over) {
  const reached = Math.max(0, ...STAGES.filter((stage) => events.some((e) => e.key === stage.key)).map((stage) => stage.rank))
  const states = { frames: events.length || over ? 'completed' : 'working' }
  for (const { key, rank } of STAGES.slice(1)) {
    const last = events.findLast((e) => e.key === key)
    if (last) states[key] = finished(last.message) || (over ? 'completed' : 'working')
    // the lead didnt send this one, we know once a later stage has started
    else states[key] = over || rank < reached ? 'skipped' : 'waiting'
  }
  return states
}

// follows one running analysis: live events, plus asking for the status every second because the stream sometimes
// drops on free hosting
export function useRun(jobId) {
  const [start] = useState(() => Date.now())
  const [events, setEvents] = useState([])
  const [status, setStatus] = useState('processing')
  const [seconds, setSeconds] = useState(0)
  const [percent, setPercent] = useState(0)
  const target = useRef(0)

  useEffect(() => {
    const update = (value) => { if (value === 'completed' || value === 'failed') setStatus(value) }
    const stream = analysisService.createEventStream(jobId, ({ agent, message, status }) => {
      const key = keyOf[agent]
      if (key && message) setEvents((list) => [...list, { key, message, t: (Date.now() - start) / 1000 }])
      update(status)
      if (status) stream.close() // that was the last event
    }, () => console.warn('live stream closed, asking for the status instead'))
    const poll = setInterval(() => {
      analysisService.getAnalysis(jobId).then((data) => update(data.status)).catch((error) => {
        if ([403, 404].includes(error.response?.status)) setStatus('missing')
        else console.error('status check failed:', error)
      })
    }, 1000)
    return () => { stream.close(); clearInterval(poll) }
  }, [jobId, start])

  const over = status === 'completed'
  const states = readStates(events, over)

  // finished stages count fully, running ones creep up to 90% of their share
  let sum = 0
  for (const { key, weight, tau } of STAGES) {
    const began = key === 'frames' ? 0 : events.find((e) => e.key === key)?.t ?? seconds
    if (states[key] === 'working') sum += weight * 0.9 * (1 - Math.exp(-(seconds - began) / tau))
    else if (states[key] !== 'waiting') sum += weight
  }
  useEffect(() => { target.current = over ? 100 : Math.min(sum, 98) })

  // the shown number moves towards the target and never goes back
  useEffect(() => {
    if (status !== 'processing' && status !== 'completed') return
    const id = setInterval(() => {
      if (!over) setSeconds((Date.now() - start) / 1000)
      setPercent((now) => {
        const next = now + Math.max(0, target.current - now) * (target.current === 100 ? 0.3 : 0.14)
        return target.current === 100 && next > 99.6 ? 100 : next
      })
    }, 100)
    return () => clearInterval(id)
  }, [start, status, over])

  return { events, states, seconds, percent, status }
}
