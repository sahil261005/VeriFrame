import React, { useEffect, useState, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { Film, Compass, Sparkles, ScanFace, Activity, FileSearch, ShieldQuestion, Scale, Check, X, LoaderCircle, Minus, TriangleAlert, Terminal } from 'lucide-react';
import { analysisService } from '../api';

// stages in graph order. match is the agent name the backend sends, rank is the order in the graph and the
// specialists share one since they run at the same time. weight is how much of the bar a stage gets
// and tau is how fast the bar creeps while it runs, in seconds
const STAGES = [
  { key: 'ingest', short: 'frames', name: 'Frame extraction', desc: 'Keyframes, close-ups and signed labels', icon: Film, rank: 0, weight: 10, tau: 3 },
  { key: 'lead', short: 'lead', match: 'Lead investigator', name: 'Lead investigator', desc: 'Decides who works on the case', icon: Compass, rank: 1, weight: 12, tau: 3 },
  { key: 'generation', short: 'AI video', match: 'AI-generation specialist', name: 'AI-generation specialist', desc: 'Looks for AI video, with our own model', icon: Sparkles, rank: 2, weight: 24, tau: 6 },
  { key: 'face', short: 'face', match: 'Face specialist', name: 'Face specialist', desc: 'Looks for swapped faces', icon: ScanFace, rank: 2, weight: 14, tau: 6 },
  { key: 'motion', short: 'motion', match: 'Motion specialist', name: 'Motion specialist', desc: 'Checks how things move', icon: Activity, rank: 2, weight: 14, tau: 6 },
  { key: 'source', short: 'source', match: 'Source and sound', name: 'Source and sound', desc: 'Reads credentials, checks the sound', icon: FileSearch, rank: 2, weight: 5, tau: 1 },
  { key: 'skeptic', short: 'skeptic', match: 'Skeptic', name: 'Skeptic', desc: 'Challenges the findings, can send one back', icon: ShieldQuestion, rank: 3, weight: 14, tau: 3 },
  { key: 'judge', short: 'judge', match: 'Judge', name: 'Judge', desc: 'Adds up the evidence', icon: Scale, rank: 4, weight: 7, tau: 1 },
];

const finalState = (message) => {
  if (/^skipped/i.test(message)) return 'skipped';
  if (/^failed/i.test(message)) return 'failed';
  if (/^completed/i.test(message)) return 'done';
  return null;
};

// every agent says "Completed", "Skipped" or "Failed" when its done, so its last message tells the state.
// thats also why a specialist shows as running again when the skeptic sends it back
function stageStates(events, completed) {
  const started = Math.max(0, ...STAGES.filter((s) => events.some((e) => e.agent === s.match)).map((s) => s.rank));
  const states = { ingest: events.length > 0 || completed ? 'done' : 'active' };
  for (const stage of STAGES.slice(1)) {
    const last = events.filter((e) => e.agent === stage.match).pop();
    if (last) states[stage.key] = finalState(last.message) || (completed ? 'done' : 'active');
    // the lead didnt send this one, we know once a later stage has started
    else states[stage.key] = completed || stage.rank < started ? 'skipped' : 'pending';
  }
  return states;
}

const STATE_LABEL = { pending: 'queued', active: 'running', done: 'done', skipped: 'not needed', failed: 'failed' };

function StatusFeed({ jobId, onAnalysisComplete }) {
  const [error, setError] = useState('');
  const [events, setEvents] = useState([]);
  const [completed, setCompleted] = useState(false);
  const [display, setDisplay] = useState(0);
  const [startTime] = useState(() => Date.now());
  const [now, setNow] = useState(startTime);
  const navigate = useNavigate();

  const targetRef = useRef(0);
  const finishedRef = useRef(false);
  const completeCb = useRef(onAnalysisComplete);
  const logRef = useRef(null);

  useEffect(() => {
    completeCb.current = onAnalysisComplete;
  }, [onAnalysisComplete]);

  // SSE plus polling the status every 1s as a backup, SSE sometimes drops on free hosting
  useEffect(() => {
    const markDone = () => setCompleted(true);
    const markFailed = () => setError('The analysis pipeline hit an error. Please try again.');

    const eventSource = analysisService.createEventStream(
      jobId,
      (data) => {
        if (data.agent && data.message) {
          setEvents((prev) => [...prev, { agent: data.agent, message: data.message, t: Date.now() }]);
        }
        if (data.status === 'completed') markDone();
        else if (data.status === 'failed') markFailed();
      },
      () => console.warn('SSE stream closed, relying on status polling')
    );

    const poll = setInterval(async () => {
      try {
        const data = await analysisService.getAnalysis(jobId);
        if (data.status === 'completed') markDone();
        else if (data.status === 'failed') markFailed();
      } catch (err) {
        console.error('status poll failed:', err);
      }
    }, 1000);

    return () => {
      eventSource?.close();
      clearInterval(poll);
    };
  }, [jobId]);

  const states = stageStates(events, completed);

  // done stages count fully, running ones creep up to 90% of their share
  // a stage counts as running from its first event, frame extraction from when the page opened
  let target = 0;
  const stageFill = {};
  for (const stage of STAGES) {
    const state = states[stage.key];
    let fill = 0;
    if (state === 'done' || state === 'skipped' || state === 'failed') fill = 1;
    else if (state === 'active') {
      const first = stage.match ? events.find((e) => e.agent === stage.match) : null;
      const elapsed = Math.max(0, now - (first ? first.t : startTime)) / 1000;
      fill = 0.9 * (1 - Math.exp(-elapsed / stage.tau));
    }
    stageFill[stage.key] = fill;
    target += stage.weight * fill;
  }
  target = completed ? 100 : Math.min(target, 98);

  useEffect(() => {
    targetRef.current = target;
  }, [target]);

  // move the shown number toward the target a bit each tick, never go backwards
  useEffect(() => {
    const id = setInterval(() => {
      setNow(Date.now());
      setDisplay((d) => {
        const t = targetRef.current;
        const next = d + Math.max(0, t - d) * (t === 100 ? 0.3 : 0.12);
        return t === 100 && 100 - next < 0.4 ? 100 : next;
      });
    }, 80);
    return () => clearInterval(id);
  }, []);

  // once the bar hits 100 go to the report
  useEffect(() => {
    if (display >= 100 && completed && !finishedRef.current) {
      finishedRef.current = true;
      const id = setTimeout(() => {
        completeCb.current?.(jobId);
        navigate(`/analysis/${jobId}`);
      }, 450);
      return () => clearTimeout(id);
    }
  }, [display, completed, jobId, navigate]);

  // scroll the log box to the newest event, only the box and not the whole page
  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
  }, [events]);

  const pct = Math.min(100, display);
  const current = [...STAGES].reverse().find((s) => states[s.key] === 'active');
  const elapsed = ((now - startTime) / 1000).toFixed(1);

  if (error) {
    return (
      <div className="card" style={{ maxWidth: '560px', margin: '48px auto 0', padding: '32px' }}>
        <span className="badge badge-manipulated"><TriangleAlert size={13} /> Failed</span>
        <h1 style={{ fontSize: '26px', margin: '14px 0 6px' }}>The analysis did not finish</h1>
        <p style={{ color: 'var(--ink-2)', marginBottom: '20px' }}>{error}</p>
        <button className="btn" onClick={() => onAnalysisComplete?.(jobId)}>Upload another video</button>
      </div>
    );
  }

  return (
    <div>
      <div className="run-head">
        <div>
          <span className="label live-pill">{!completed && <span className="live-dot" />}Live LangGraph stream · case {jobId.slice(0, 8)}</span>
          <h1>{completed ? 'Analysis complete' : 'Analyzing your video'}</h1>
        </div>
        <span className="mono muted" style={{ fontSize: '13px' }}>elapsed {elapsed}s</span>
      </div>

      <div className="card progress-sheet">
        <div className="progress-top">
          <div className="progress-pct">{Math.floor(pct)}<small>%</small></div>
          <div className="progress-now">
            <span className="label">{completed ? 'done' : 'now running'}</span>
            <strong>{completed ? 'Opening the report…' : current ? current.name : 'Connecting…'}</strong>
            <span className="muted" style={{ fontSize: '13px' }}>{completed ? 'Verdict ready' : current ? current.desc : 'Waiting for the first agent event'}</span>
          </div>
        </div>
        <div className="segbar" role="progressbar" aria-valuenow={Math.floor(pct)} aria-valuemin={0} aria-valuemax={100}>
          {STAGES.map((stage) => (
            <div key={stage.key} className={`seg ${states[stage.key]}`} style={{ flex: stage.weight }}>
              <div className="seg-fill" style={{ width: `${(completed ? 1 : stageFill[stage.key]) * 100}%` }} />
            </div>
          ))}
        </div>
        <div className="seg-labels">
          {STAGES.map((stage) => <span key={stage.key} style={{ flex: stage.weight }}>{stage.short}</span>)}
        </div>
      </div>

      <div className="run-grid">
        <div className="card">
          <div className="section-title"><h2>The team</h2><span className="label">{Object.values(states).filter((v) => v !== 'pending' && v !== 'active').length} / {STAGES.length} finished</span></div>
          <div className="stepper">
            {STAGES.map((stage) => {
              const state = states[stage.key];
              const Icon = stage.icon;
              const StateIcon = { done: Check, skipped: Minus, failed: X }[state];
              return (
                <div key={stage.key} className={`step ${state}`}>
                  <div className="step-icon">
                    {state === 'active' ? <LoaderCircle size={15} style={{ animation: 'spin 1s linear infinite' }} /> : StateIcon ? <StateIcon size={15} /> : <Icon size={15} />}
                  </div>
                  <div style={{ minWidth: 0 }}>
                    <div className="step-name">{stage.name}</div>
                    <div className="step-desc">{stage.desc}</div>
                  </div>
                  <div className="step-state">{STATE_LABEL[state]}</div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="card">
          <div className="section-title"><h2>Event stream</h2><span className="label"><Terminal size={12} style={{ verticalAlign: '-2px' }} /> text/event-stream</span></div>
          <div className="terminal" ref={logRef}>
            {events.length === 0 ? (
              <div className="muted">Connecting to the agent stream…</div>
            ) : (
              events.map((evt, idx) => (
                <div key={idx} className="log-line">
                  <span className="log-time">+{((evt.t - startTime) / 1000).toFixed(1)}s</span>
                  <span><span className="log-agent">{evt.agent}</span><span className="log-msg">{evt.message}</span></span>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default StatusFeed;
