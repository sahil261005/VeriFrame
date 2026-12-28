import { useRef, useState } from 'react'
import { X } from 'lucide-react'
import { Section } from './TeamReport'

export default function Frames({ frames, notes }) {
  const [open, setOpen] = useState(null)
  const dialog = useRef()
  if (!frames.length) return null
  // the notes have times like "1.333" or "1.333s", so they are matched with a little room for rounding
  const noteAt = (time) => notes[Object.keys(notes).find((key) => Math.abs(parseFloat(key) - Number(time)) < 0.15)]
  const caption = (frame) => <p><strong>{Number(frame.timestamp).toFixed(1)} s</strong> {noteAt(frame.timestamp)}</p>
  const show = (frame) => { setOpen(frame); dialog.current.showModal() }
  return (
    <Section title="Frames they looked at" text={`${Object.keys(notes).length ? 'With the notes of the most suspicious specialist. ' : ''}Choose a frame to see it larger.`}>
      <ul className="stills">
        {frames.map((frame) => (
          <li key={frame.timestamp}>
            <button type="button" onClick={() => show(frame)}><img src={frame.image_b64} alt={`Frame at second ${frame.timestamp}`} /></button>
            {caption(frame)}
          </li>
        ))}
      </ul>
      <dialog ref={dialog} onClick={(e) => e.target === dialog.current && dialog.current.close()} aria-label="Frame">
        {open && (
          <>
            <img src={open.image_b64} alt={`Frame at second ${open.timestamp}`} />
            {caption(open)}
            <button type="button" className="text-button" onClick={() => dialog.current.close()}><X size={16} aria-hidden="true" /> Close</button>
          </>
        )}
      </dialog>
    </Section>
  )
}
