import { useState } from 'react'
import { EPOCHS } from '../data/results'

// the learning curve: 7 measurements, before training and after each of the 6 rounds
const W = 460, H = 260, LEFT = 24, RIGHT = 40, TOP = 14, BOTTOM = 32
const x = (round) => LEFT + (round / 6) * (W - LEFT - RIGHT)
const y = (auc) => TOP + ((1 - auc) / 0.34) * (H - TOP - BOTTOM)
const line = (key) => EPOCHS.map((e, i) => `${i ? 'L' : 'M'}${x(i)} ${y(e[key])}`).join('')

export default function Curve() {
  const [round, setRound] = useState(3)
  const pick = (event) => {
    const { left, width } = event.currentTarget.getBoundingClientRect()
    const at = ((event.clientX - left) / width) * W
    setRound(Math.max(0, Math.min(6, Math.round(((at - LEFT) / (W - LEFT - RIGHT)) * 6))))
  }
  const now = EPOCHS[round]
  return (
    <figure className="curve">
      <p>
        <strong>{round ? `After round ${round}` : 'Before training'}</strong>
        <span className="clean">{now.clean.toFixed(2)} on clean clips</span>
        <span className="copies">{now.copies.toFixed(2)} on bad copies</span>
      </p>
      <svg viewBox={`0 0 ${W} ${H}`} onPointerMove={pick} onPointerLeave={() => setRound(3)} role="img"
        aria-label="AUC on validation clips. Clean clips: 0.77 before training, 0.96 after round 3. Bad copies: 0.70 before, 0.95 after.">
        {[0.7, 0.8, 0.9, 1].map((v) => (
          <g key={v}><line x1={LEFT} x2={W - RIGHT + 8} y1={y(v)} y2={y(v)} className="grid" /><text x={W - RIGHT + 14} y={y(v) + 4}>{v.toFixed(1)}</text></g>
        ))}
        <line x1={x(round)} x2={x(round)} y1={TOP} y2={H - BOTTOM} className="cursor" />
        {['copies', 'clean'].map((key) => (
          <g key={key} className={key}>
            <path d={line(key)} />
            {EPOCHS.map((e, i) => <circle key={i} cx={x(i)} cy={y(e[key])} r={i === round ? 6 : 3.5} />)}
          </g>
        ))}
        {EPOCHS.map((_, i) => <text key={i} x={x(i)} y={H - 8} textAnchor="middle">{i || 'before'}</text>)}
      </svg>
      <figcaption>AUC on clips it never trained on. 0.5 is guessing, 1.0 is perfect.</figcaption>
    </figure>
  )
}
