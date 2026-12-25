import { Sparkles, ScanFace, Activity, FileSearch, Compass, ShieldQuestion, TriangleAlert, Undo2, Wrench } from 'lucide-react';

const ICONS = { generation: Sparkles, face: ScanFace, motion: Activity };
const KIND = { ai_generated: 'AI-generated', face_swap: 'Face swap', altered: 'Altered' };
const TOOL = {
  watch_video: 'watched the video with sound', zoom: 'zoomed in', zoom_face: 'zoomed into the face', consecutive_frames: 'frame-by-frame view',
  measure_motion: 'measured motion', measure_noise: 'measured grain',
};
const SUPPORT = { solid: ['badge-authentic', 'Solid'], weak: ['badge-uncertain', 'Weak'], unsupported: ['badge-manipulated', 'Unsupported'] };

function SpecialistCard({ name, finding, review }) {
  const Icon = ICONS[name];
  const { opinion, measurement, tools = [] } = finding;
  const [badgeClass, badgeText] = finding.second_look ? ['badge-neutral', 'Looked twice'] : SUPPORT[review?.support] || ['badge-neutral', 'Not challenged'];
  return (
    <div className="card agent-card">
      <div className="agent-head">
        <div className="agent-icon"><Icon size={16} /></div>
        <span className={`badge ${badgeClass}`} title={review ? `Skeptic: ${review.reason}` : undefined}>{badgeText}</span>
      </div>
      <div className="agent-name">{finding.title}</div>
      <div className="team-question">{finding.question}</div>
      <div className="agent-desc">{opinion ? opinion.summary : 'The AI models were not reachable, so there is no opinion.'}</div>
      {finding.second_look && (
        <div className="team-note"><Undo2 size={13} /><span>Sent back by the skeptic: {finding.second_look}</span></div>
      )}
      {tools.length > 0 && (
        <div className="team-note"><Wrench size={13} /><span>Used: {[...new Set(tools)].map((t) => TOOL[t] || t).join(', ')}</span></div>
      )}
      <div className="agent-facts">
        <div className="agent-fact">
          <span className="label">Opinion (0 real, 1 fake)</span>
          <span>
            {opinion ? opinion.fake_score.toFixed(2) : 'none'}
            {finding.first_opinion && `, average of ${finding.first_opinion.fake_score.toFixed(2)} and ${opinion.second_score.toFixed(2)}`}
          </span>
        </div>
        {measurement && (
          <div className="agent-fact"><span className="label">{measurement.name}</span><span>{measurement.text}</span></div>
        )}
      </div>
    </div>
  );
}

// bars go left for real and right for fake, so the sides carry the meaning and not only the colors
function EvidenceChart({ evidence, scores = {} }) {
  const max = Math.max(3, ...evidence.map((e) => Math.abs(e.points)));
  return (
    <div className="card">
      <div className="section-title">
        <h2>How the judge added it up</h2>
        <span className="label">{KIND[evidence[0].kind]}? evidence points</span>
      </div>
      <div className="evidence">
        <div className="evidence-row evidence-head">
          <span />
          <span className="evidence-sides"><span>speaks for real</span><span>speaks for fake</span></span>
          <span />
        </div>
        {evidence.map((e, i) => (
          <div key={i} className="evidence-row" title={e.detail}>
            <span className="evidence-name">{e.source}</span>
            <span className="evidence-track">
              <span className={`evidence-bar ${e.points < 0 ? 'real' : 'fake'}`} style={{ width: `${(Math.abs(e.points) / max) * 50}%` }} />
            </span>
            <span className="mono evidence-value">{e.points > 0 ? '+' : ''}{e.points.toFixed(1)}</span>
          </div>
        ))}
      </div>
      <p className="muted" style={{ fontSize: '12.5px', marginTop: '14px' }}>
        The judge asks three questions separately and the strongest one decides:{' '}
        {Object.entries(scores).map(([kind, score]) => `${KIND[kind]} ${Math.round(score * 100)}`).join(', ')} (out of 100).
        Agents that did better in testing can add more points.
      </p>
    </div>
  );
}

function TeamBoard({ team, isPartial }) {
  const { lead, findings, skeptic, evidence } = team;
  const reviews = Object.fromEntries((skeptic.reviews || []).map((r) => [r.specialist, r]));
  const specialists = Object.keys(ICONS).filter((name) => findings[name]);
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      {isPartial && (
        <div className="banner banner-warning">
          <TriangleAlert size={18} />
          <div><strong>Partial analysis.</strong> Not every agent could finish, so the verdict rests on the others.</div>
        </div>
      )}
      {evidence.length > 0 && <EvidenceChart evidence={evidence} scores={team.scores} />}
      <div className="section-title" style={{ marginBottom: 0, marginTop: '6px' }}>
        <h2>What the team found</h2>
        <span className="label">{specialists.length} specialist{specialists.length === 1 ? '' : 's'} on this case</span>
      </div>
      <div className="card team-voice"><Compass size={16} /><div><strong>Lead investigator</strong><p>{lead.first_impression}</p></div></div>
      {specialists.length > 0 && (
        <div className="agent-grid">
          {specialists.map((name) => <SpecialistCard key={name} name={name} finding={findings[name]} review={reviews[name]} />)}
        </div>
      )}
      {findings.source && (
        <div className="card team-voice"><FileSearch size={16} /><div><strong>Source and sound</strong><p>{findings.source.summary}</p></div></div>
      )}
      {skeptic.summary && (
        <div className="card team-voice"><ShieldQuestion size={16} /><div><strong>Skeptic</strong><p>{skeptic.summary}</p></div></div>
      )}
    </div>
  );
}

export default TeamBoard;
