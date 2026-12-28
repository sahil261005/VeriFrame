import Reading from '../Reading'
import { Section } from './TeamReport'

// reports from before the agent team. new ones use TeamReport

function rows({ visual_agent: visual = {}, temporal_agent: temporal = {}, audio_agent: audio = {}, generative_agent: generative = {}, llm_agent: llm = {}, provenance_agent: source = {} }) {
  const signed = source.c2pa_ai_generated && source.c2pa_signature_valid
  const skipped = 'Skipped, because the signed label already says that this video is AI-made.'
  const maker = source.c2pa_generator || 'an unknown tool'
  // the text starts with technical details, the summary of the model comes after "): "
  const text = llm.reasoning || '', cut = text.indexOf('): ')
  return [
    ['source', 'Signed label', source, !source.c2pa_present ? 'The file has no signed credentials. That is normal and says nothing either way.'
      : source.c2pa_ai_generated ? `The signed label says that AI made this video, with ${maker}.` : `Signed by ${maker}, and no AI is mentioned.`],
    ['face', 'Face-swap model', visual, visual.status !== 'skipped' ? 'Looks at the frames that show a face.' : signed ? skipped : 'No face in this video.'],
    ['generation', 'AI-video model', generative, generative.status === 'skipped' && signed ? skipped : 'Looks for traces of AI video generators. A low score does not prove that a video is real.'],
    ['motion', 'Motion check', temporal, 'Compares neighbouring frames and looks for sudden jumps.'],
    ['source', 'Sound', audio.has_audio ? audio : { status: 'skipped' }, audio.has_audio ? audio.details?.summary || 'Checks the voice and if the mouth fits to it.' : 'This video has no sound.'],
    ['lead', 'Language model', llm, (llm.status === 'success' && cut >= 0 ? text.slice(cut + 3) : text) || 'Looks at the most suspicious frames.'],
  ]
}

export default function OldReport({ breakdown = {} }) {
  return (
    <Section title="What the agents found" text="This report was made with an earlier version of VeriFrame.">
      {rows(breakdown).map(([color, name, { status, score }, text]) => (
        <article key={name} className="agent-said" style={{ '--color': `var(--${color})` }}>
          <h3>{name}</h3>
          <blockquote>{status === 'failed' ? 'This agent failed.' : text}</blockquote>
          {['success', 'fallback'].includes(status) && <Reading label="Score" value={score || 0} />}
        </article>
      ))}
    </Section>
  )
}
