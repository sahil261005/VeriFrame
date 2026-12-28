import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { QuadraticBezierCurve3, Vector3 } from 'three'
import Scene from './Scene'
import { ease } from './useTilt'
import { COLORS } from '../colors'

// where the agents are, in percent of the picture from the left and from the top
const AGENTS = {
  lead: { name: 'Lead', at: [11, 46], shape: <sphereGeometry args={[0.46, 32, 24]} /> },
  generation: { name: 'AI generation', at: [39, 13], shape: <icosahedronGeometry args={[0.52]} /> },
  face: { name: 'Face', at: [39, 36], shape: <capsuleGeometry args={[0.32, 0.36, 8, 24]} /> },
  motion: { name: 'Motion', at: [39, 59], shape: <coneGeometry args={[0.46, 0.86, 32]} /> },
  source: { name: 'Source and sound', at: [39, 82], shape: <cylinderGeometry args={[0.42, 0.42, 0.3, 32]} /> },
  skeptic: { name: 'Skeptic', at: [66, 46], shape: <octahedronGeometry args={[0.56]} /> },
  judge: { name: 'Judge', at: [89, 46], shape: <boxGeometry args={[0.74, 0.74, 0.74]} /> },
}
const LINKS = [
  ['lead', 'generation'], ['lead', 'face'], ['lead', 'motion'], ['lead', 'source'],
  ['generation', 'skeptic'], ['face', 'skeptic'], ['motion', 'skeptic'], ['source', 'skeptic'], ['skeptic', 'judge'],
]
const GREY = '#4b5358'
// on a phone the graph runs from top to bottom
const place = ([left, top], tall) => (tall ? [top * 1.08, left * 0.94] : [left, top])
const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches

function Agent({ position, shape, color, state, onClick }) {
  const mesh = useRef()
  const working = state === 'working'
  useFrame(({ invalidate }, delta) => {
    const growing = ease(mesh.current.scale, 'x', working ? 1.35 : 1, delta)
    mesh.current.scale.setScalar(mesh.current.scale.x)
    if (working && !still) mesh.current.rotation.y += Math.min(delta, 0.05)
    if (growing || (working && !still)) invalidate()
  })
  return (
    <mesh ref={mesh} position={position} rotation={[0.35, 0.4, 0]} onClick={onClick}>
      {shape}
      <meshStandardMaterial color={state === 'waiting' || state === 'skipped' ? GREY : color} roughness={0.55} />
    </mesh>
  )
}

function Link({ from, to, color }) {
  const x = to[0] - from[0], y = to[1] - from[1]
  return (
    <mesh position={[from[0] + x / 2, from[1] + y / 2, -1]} rotation={[0, 0, Math.atan2(y, x)]}>
      <boxGeometry args={[Math.hypot(x, y), color === GREY ? 0.025 : 0.05, 0.01]} />
      <meshBasicMaterial color={color} />
    </mesh>
  )
}

// the way back when the skeptic wants a second look
function Back({ from, to }) {
  const curve = useMemo(() => {
    const side = Math.abs(from[0] - to[0]) > Math.abs(from[1] - to[1]) ? [0, Math.sign(to[1] - from[1]) * 1.4] : [Math.sign(to[0] - from[0]) * 1.4, 0]
    const middle = [(from[0] + to[0]) / 2 + side[0], (from[1] + to[1]) / 2 + side[1]]
    return new QuadraticBezierCurve3(...[from, middle, to].map(([x, y]) => new Vector3(x, y, -1)))
  }, [from, to])
  return <mesh><tubeGeometry args={[curve, 24, 0.035, 6]} /><meshBasicMaterial color={COLORS.skeptic} /></mesh>
}

function Team({ states, again, tall, onPick }) {
  const viewport = useThree((state) => state.viewport)
  const points = useMemo(() => Object.fromEntries(Object.entries(AGENTS).map(([key, { at }]) => {
    const [left, top] = place(at, tall)
    return [key, [(left / 100 - 0.5) * viewport.width, (0.5 - top / 100) * viewport.height, 0]]
  })), [tall, viewport.width, viewport.height])
  return (
    <>
      <ambientLight intensity={1.3} />
      <directionalLight position={[-3, 5, 6]} intensity={2.6} />
      {LINKS.map(([from, to]) => <Link key={from + to} from={points[from]} to={points[to]} color={states[to] === 'working' && !again ? COLORS[to] : GREY} />)}
      {again && <Back from={points.skeptic} to={points[again]} />}
      {Object.entries(AGENTS).map(([key, { shape }]) => (
        <Agent key={key} position={points[key]} shape={shape} color={COLORS[key]} state={states[key]} onClick={onPick && (() => onPick(key))} />
      ))}
    </>
  )
}

// states: waiting, working, completed, skipped or failed for every agent.
// again: the specialist that the skeptic sent back
export default function TeamGraph({ states, again, onPick }) {
  const [tall, setTall] = useState(window.innerWidth < 560)
  useEffect(() => {
    const resize = () => setTall(window.innerWidth < 560)
    window.addEventListener('resize', resize)
    return () => window.removeEventListener('resize', resize)
  }, [])
  const Label = onPick ? 'button' : 'span'
  return (
    <>
      <Scene orthographic camera={{ position: [0, 0, 10], zoom: 58 }}><Team states={states} again={again} tall={tall} onPick={onPick} /></Scene>
      {Object.entries(AGENTS).map(([key, { name, at }]) => {
        const [left, top] = place(at, tall)
        return (
          <Label key={key} className="graph-label" style={{ left: `${left}%`, top: `${top}%` }}
            aria-pressed={onPick && states[key] === 'working'} onClick={onPick && (() => onPick(key))}>{name}</Label>
        )
      })}
    </>
  )
}
