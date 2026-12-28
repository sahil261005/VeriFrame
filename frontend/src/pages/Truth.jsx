import { useState } from 'react'
import { analysisService } from '../api'
import { Section } from './TeamReport'

const ANSWERS = [['AUTHENTIC', 'Real'], ['AI_GENERATED', 'AI-generated'], ['FACE_SWAP', 'Face swap'], ['ALTERED', 'Altered']]

// people have the last word. a known answer next to the evidence shows where the judge is wrong
export default function Truth({ jobId, saved }) {
  const [truth, setTruth] = useState(saved)
  const [message, setMessage] = useState('')

  const save = async (answer) => {
    try {
      await analysisService.saveTruth(jobId, answer)
      setTruth(answer)
      setMessage('Saved with this report.')
    } catch {
      setMessage('That could not be saved. Try again.')
    }
  }

  return (
    <Section title="You have the last word" text="AI agents made this report and they can be wrong. Don’t use it as the only proof against someone.">
      <p>Do you know for sure what this video is? Your answer helps to find the cases where the team is wrong.</p>
      <div className="row truth">
        {ANSWERS.map(([key, name]) => (
          <button key={key} type="button" className="choice" aria-pressed={truth === key} onClick={() => save(key)}>{name}</button>
        ))}
      </div>
      <p className="note" role="status">{message}</p>
    </Section>
  )
}
