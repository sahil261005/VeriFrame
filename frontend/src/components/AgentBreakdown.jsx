import React from 'react';
import { ScanFace, Activity, AudioWaveform, BrainCircuit, BadgeCheck, TriangleAlert, ShieldAlert, FileSearch, Sparkles } from 'lucide-react';
import ThresholdMeter from './ThresholdMeter';

const STATUS_BADGE = {
  success: ['badge-authentic', 'Ran'],
  fallback: ['badge-uncertain', 'Heuristics'],
  skipped: ['badge-neutral', 'Skipped'],
  failed: ['badge-manipulated', 'Failed'],
};

// 0 means it looks real so green, 1 means it looks fake so red
const scoreColor = (s) => (s >= 0.48 ? 'var(--bad)' : s >= 0.3 ? 'var(--warn)' : 'var(--ok)');

function AgentCard({ icon: Icon, title, status, badgeText, description, scoreLabel, score, footnote }) {
  const [badgeClass, defaultText] = STATUS_BADGE[status] || ['badge-neutral', status || 'n/a'];
  const hasScore = typeof score === 'number';
  return (
    <div className="card agent-card" style={{ opacity: status === 'failed' ? 0.6 : 1 }}>
      <div className="agent-head">
        <div className="agent-icon"><Icon size={16} /></div>
        <span className={`badge ${badgeClass}`}>{badgeText || defaultText}</span>
      </div>
      <div className="agent-name">{title}</div>
      <div className="agent-desc" title={typeof description === 'string' ? description : undefined}>
        <span style={{ display: '-webkit-box', WebkitLineClamp: 5, WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>{description}</span>
      </div>
      <div className="score-row" style={{ marginTop: 'auto' }}>
        <span>{scoreLabel}</span>
        <strong style={{ color: hasScore ? scoreColor(score) : 'var(--text-muted)' }}>{hasScore ? score.toFixed(2) : 'N/A'}</strong>
      </div>
      {hasScore ? <ThresholdMeter score={score} color={scoreColor(score)} old compact /> : <div className="meter" style={{ height: '6px', opacity: 0.45 }} />}
      {footnote && <div className="muted" style={{ fontSize: '11.5px' }}>{footnote}</div>}
    </div>
  );
}

// provenance doesnt have a 0-1 fake score, it just says what the file claims about itself
// so we show those facts instead of a meter
function ProvenanceCard({ provenance }) {
  const found = !!provenance.c2pa_present;
  const aiLabel = found && !!provenance.c2pa_ai_generated;
  const badgeClass = aiLabel ? 'badge-manipulated' : found ? 'badge-authentic' : 'badge-neutral';
  const badgeText = aiLabel ? 'AI label' : found ? 'Signed' : 'None found';
  const generator = provenance.c2pa_generator;
  const description = aiLabel
    ? `The file's signed metadata declares it AI-generated${generator ? ` by ${generator}` : ''}. This counts as strong evidence.`
    : found
      ? `Signed by ${generator || 'an unknown tool'}, with no AI generation declared.`
      : 'No signed Content Credentials in this file. Cameras, screen recordings and re-uploads usually carry none, so this is neutral and does not prove the video is real.';
  const credentials = found
    ? `${aiLabel ? 'AI-generated' : 'Signed'} · ${provenance.c2pa_signature_valid ? 'signature valid' : 'signature unverified'}`
    : 'None found';
  const metadata = provenance.metadata_stripped === false && provenance.encoder && provenance.encoder !== 'unknown'
    ? `Encoder: ${provenance.encoder}`
    : 'No encoder tag found';
  return (
    <div className="card agent-card">
      <div className="agent-head">
        <div className="agent-icon"><FileSearch size={16} /></div>
        <span className={`badge ${badgeClass}`}>{badgeText}</span>
      </div>
      <div className="agent-name">Provenance</div>
      <div className="agent-desc">{description}</div>
      <div className="agent-facts">
        <div className="agent-fact"><span className="label">C2PA credentials</span><span>{credentials}</span></div>
        <div className="agent-fact"><span className="label">File metadata</span><span>{metadata}</span></div>
      </div>
    </div>
  );
}

// reports from before the agent team, new ones use TeamBoard
function AgentBreakdown({ breakdown, isPartial }) {
  const visual = breakdown?.visual_agent || {};
  const temporal = breakdown?.temporal_agent || {};
  const audio = breakdown?.audio_agent || {};
  const generative = breakdown?.generative_agent || {};
  const llm = breakdown?.llm_agent || {};
  const provenance = breakdown?.provenance_agent || {};
  // backend skips the image models if signed C2PA credentials already say its AI made
  const signedAsAi = provenance.c2pa_ai_generated && provenance.c2pa_signature_valid;
  const visualSkippedForC2pa = visual.status === 'skipped' && signedAsAi;

  // reasoning starts with "<provider> ...analyzed N frames (Tools: ...)"
// and the gemini summary comes after the "): " part
  const llmReasoning = llm.reasoning || '';
  const llmProvider = llmReasoning.startsWith('Gemini') ? 'Gemini' : llmReasoning.startsWith('Groq') ? 'Groq' : 'LLM';
  const summaryStart = llmReasoning.indexOf('): ');
  const llmSummary = llm.status === 'success' && summaryStart !== -1 ? llmReasoning.slice(summaryStart + 3) : llmReasoning;

  const ran = (agent) => agent.status === 'success' || agent.status === 'fallback';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      {isPartial && (
        <div className="banner banner-warning">
          <TriangleAlert size={18} />
          <div><strong>Partial analysis.</strong> Some agents failed, so their weight was shared among the agents that ran.</div>
        </div>
      )}

      {provenance.c2pa_present && (
        <div className={`banner ${provenance.c2pa_ai_generated ? 'banner-danger' : 'banner-success'}`}>
          {provenance.c2pa_ai_generated ? <ShieldAlert size={18} /> : <BadgeCheck size={18} />}
          <div>
            <strong>Content Credentials (C2PA) found.</strong>{' '}
            {provenance.c2pa_ai_generated
              ? `The file's signed metadata declares it AI-generated${provenance.c2pa_generator ? ` (signed with ${provenance.c2pa_generator})` : ''}. This alone is strong evidence, so the verdict is at least 95% manipulated.`
              : `Signed by ${provenance.c2pa_generator || 'an unknown tool'}, with no AI generation declared.`}
            {!provenance.c2pa_signature_valid && ' The signature could not be verified.'}
          </div>
        </div>
      )}

      <div className="section-title" style={{ marginBottom: 0, marginTop: '6px' }}>
        <h2>Evidence by agent</h2>
        <span className="label">0 looks real · 1 looks fake · ticks at .30 and .48</span>
      </div>

      <div className="agent-grid">
        <ProvenanceCard provenance={provenance} />
        <AgentCard
          icon={ScanFace}
          title="Visual forensics"
          status={visual.status}
          badgeText={visual.status === 'skipped' ? (visualSkippedForC2pa ? 'Not needed' : 'No face') : undefined}
          description={visualSkippedForC2pa
            ? 'Skipped to save time: the signed C2PA credentials already prove this video is AI-generated.'
            : 'Face-swap detector (ViT) on frames that contain a face. It is not built to spot fully AI-generated video.'}
          scoreLabel="Face-swap score"
          score={ran(visual) ? visual.score || 0 : undefined}
        />
        <AgentCard
          icon={Sparkles}
          title="AI-video detector"
          status={generative.status}
          badgeText={generative.status === 'skipped' && signedAsAi ? 'Not needed' : undefined}
          description={generative.status === 'skipped' && signedAsAi
            ? 'Skipped to save time: the signed C2PA credentials already prove this video is AI-generated.'
            : 'Our own fine-tuned vision model, looking for traces of AI video generators. A high score counts against the video. A low score does not prove it is real.'}
          scoreLabel="AI-video score"
          score={ran(generative) ? generative.score || 0 : undefined}
        />
        <AgentCard
          icon={Activity}
          title="Temporal consistency"
          status={temporal.status}
          description="Compares consecutive frames for sudden motion spikes and facial-landmark jitter."
          scoreLabel="Anomaly score"
          score={ran(temporal) ? temporal.score || 0 : undefined}
          footnote={ran(temporal) && (temporal.score || 0) < 0.05 ? 'Smooth, natural motion. Modern AI video is often smooth too.' : null}
        />
        <AgentCard
          icon={AudioWaveform}
          title="Audio & lip-sync"
          status={audio.has_audio ? audio.status : 'skipped'}
          badgeText={!audio.has_audio ? 'Silent' : undefined}
          description={audio.has_audio ? (audio.details?.summary || 'Spectral cutoff, voice cadence and mouth-to-voice sync.') : 'No audio track in this video.'}
          scoreLabel="Audio fake score"
          score={audio.has_audio && ran(audio) ? audio.score || 0 : undefined}
        />
        <AgentCard
          icon={BrainCircuit}
          title={`LLM · ${llmProvider}`}
          status={llm.status}
          description={llmSummary || 'A vision LLM reviews the most suspicious frames and explains what looks wrong.'}
          scoreLabel="Fake score"
          score={llm.status === 'success' ? llm.score || 0 : undefined}
        />
      </div>
    </div>
  );
}

export default AgentBreakdown;
