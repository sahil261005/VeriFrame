import { lazy, useEffect, useState } from 'react'
import ThreeD from '../three/ThreeD'
import { CLIPS, countOf, placesOf } from '../data/clips'
import { useSeen } from '../useSeen'

const AI = CLIPS.filter((clip) => clip.ai).length

const Sorter = lazy(() => import('../three/Sorter'))

// the same thing without 3D
function Flat({ when }) {
  return (
    <div className="flat-sorter" aria-hidden="true">
      {placesOf(when, 6.6, 1.5).map(({ x, lane }, i) => (
        <i key={i} className={CLIPS[i].ai ? 'fake' : 'real'} style={{ left: `${50 + x}%`, top: `${CLIPS[i].ai ? 53 + lane * 2 : 45 - lane * 2}%` }} />
      ))}
    </div>
  )
}

export default function Sorting() {
  const [box, seen] = useSeen()
  const [when, setWhen] = useState('before')
  const [picked, setPicked] = useState(null)
  const [count, setCount] = useState(null) // runs along while the cards fly
  const end = countOf(when)
  const { caught, accused } = count ?? end
  const clip = CLIPS[picked]
  const said = (score) => (score > 0 ? 'AI' : 'real')

  // shows once what the training did
  useEffect(() => {
    if (!seen) return
    const timer = setTimeout(() => setWhen('after'), 3600)
    return () => clearTimeout(timer)
  }, [seen])

  return (
    <figure className="sorting" ref={box}>
      <div className="sorting-top">
        <div className="switch" role="group" aria-label="Show the model">
          {['before', 'after'].map((key) => (
            <button key={key} type="button" aria-pressed={when === key} onClick={() => setWhen(key)}>{key === 'before' ? 'Before training' : 'After training'}</button>
          ))}
        </div>
        <p>Catches <strong className="fake">{caught} of {AI}</strong> AI clips, accuses <strong className="real">{accused} of {CLIPS.length - AI}</strong> real ones</p>
      </div>
      <div className="sorting-scene">
        <ThreeD flat={<Flat when={when} />}><Sorter when={when} picked={picked} onPick={setPicked} onCount={setCount} /></ThreeD>
        <span>My model says real</span>
        <span>My model says AI</span>
      </div>
      <figcaption>
        {clip
          ? `${clip.ai ? 'Made by' : 'Real, from'} ${clip.from}. ${said(clip.before) === said(clip.after)
            ? `My model says ${said(clip.after)}, before and after training.`
            : `Before training my model said ${said(clip.before)}, now it says ${said(clip.after)}.`}`
          : 'Orange edge: made by AI. Green edge: real. These 319 clips were kept out of the training and squeezed like in a messenger app. Point at one to see what it is. Private videos and clips from YouTube are blurred.'}
      </figcaption>
    </figure>
  )
}
