import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame, useLoader, useThree } from '@react-three/fiber'
import { Pause, Play } from 'lucide-react'
import { SRGBColorSpace, TextureLoader, VideoTexture } from 'three'
import { COLORS } from '../colors'
import { FRAMES } from '../data/run'
import Scene from './Scene'
import { ease, useTilt } from './useTilt'

// block.webp has every 12th frame of the clip, 5 in a row
const COUNT = 20
const SPEED = 13

// which of the 20 pictures are closest to the frames this agent looked at
const framesOf = (who) => Object.keys(FRAMES).filter((frame) => FRAMES[frame].includes(who)).map((frame) => Math.round(frame / 12))

function Block({ step, who, running, onNext }) {
  const sheet = useLoader(TextureLoader, '/film/block.webp')
  const pictures = useMemo(() => Array.from({ length: COUNT }, (_, i) => {
    const picture = sheet.clone()
    picture.colorSpace = SRGBColorSpace
    picture.repeat.set(1 / 5, 1 / 4)
    picture.offset.set((i % 5) / 5, 1 - (Math.floor(i / 5) + 1) / 4)
    return picture
  }), [sheet])

  const [video] = useState(() => Object.assign(document.createElement('video'), { src: '/film/speech.mp4', muted: true, loop: true, playsInline: true }))
  const playing = useMemo(() => Object.assign(new VideoTexture(video), { colorSpace: SRGBColorSpace }), [video])
  const { invalidate, frameloop } = useThree()
  const [started, setStarted] = useState(false)

  // the video has 24 pictures per second, so drawing more often would be a waste
  const active = running && frameloop !== 'never'
  useEffect(() => {
    if (!active) return
    video.play().then(() => setStarted(true)).catch(() => {})
    const id = setInterval(invalidate, 1000 / 24)
    return () => { video.pause(); clearInterval(id) }
  }, [video, active, invalidate])

  useEffect(() => {
    if (!active) return
    const id = setTimeout(onNext, who ? 1400 : 1100)
    return () => clearTimeout(id)
  }, [active, step, who, onNext])

  // scrolling pulls the frames apart
  const scrolled = useRef(0)
  useEffect(() => {
    const scroll = () => {
      scrolled.current = Math.min(1, window.scrollY / window.innerHeight) * 0.2
      invalidate()
    }
    window.addEventListener('scroll', scroll, { passive: true })
    return () => window.removeEventListener('scroll', scroll)
  }, [invalidate])

  // a light in the agent's colour runs through the stack and lifts the frames this agent looked at
  const light = useRef()
  const lightAt = useRef(0)
  useEffect(() => { lightAt.current = 0; invalidate() }, [step, invalidate])

  const closed = step === 0
  const picked = useMemo(() => framesOf(who), [who])
  const cards = useRef()
  const group = useTilt(closed ? 0.06 : 0.2, closed ? -0.2 : who ? -0.8 : -0.62, 0.12, SPEED)
  useFrame((_, delta) => {
    const gap = (closed ? 0.028 : 0.13) + scrolled.current
    let moving = lightAt.current < COUNT
    lightAt.current = Math.min(COUNT, lightAt.current + Math.min(delta, 0.05) * 45)
    light.current.visible = Boolean(who) && moving
    light.current.position.z = (8 - lightAt.current) * gap

    // the closed video is a little bigger, the open stack moves down to make room for the lifted frames
    const all = group.current
    moving = ease(all.scale, 'x', closed ? 1.2 : 0.92, delta, SPEED) || moving
    all.scale.setScalar(all.scale.x)
    moving = ease(all.position, 'y', who ? -0.12 : 0, delta, SPEED) || moving

    cards.current.children.forEach((card, i) => {
      const up = picked.includes(i) && lightAt.current > i
      const color = card.material[4].color
      card.children[0].visible = up
      moving = ease(card.position, 'z', (8 - i) * gap, delta, SPEED) || moving
      moving = ease(card.position, 'y', up ? 0.65 : 0, delta, SPEED) || moving
      moving = ease(color, 'r', who && !up ? 0.4 : 1, delta, SPEED) || moving
      color.setScalar(color.r)
    })
    if (moving) invalidate()
  })

  return (
    <group ref={group} rotation={[0.06, -0.2, 0]} scale={1.2}>
      <group ref={cards}>
        {pictures.map((picture, i) => (
          <mesh key={i} position={[0, 0, (8 - i) * 0.028]}>
            <boxGeometry args={[3.2, 1.8, 0.025]} />
            {[0, 1, 2, 3, 5].map((side) => <meshBasicMaterial key={side} attach={`material-${side}`} color="#7d7a74" />)}
            <meshBasicMaterial attach="material-4" map={i === 0 && started ? playing : picture} key={i === 0 && started ? 'video' : 'still'} />
            <mesh visible={false}>
              <boxGeometry args={[3.27, 1.87, 0.015]} />
              <meshBasicMaterial color={COLORS[who]} />
            </mesh>
          </mesh>
        ))}
      </group>
      <mesh ref={light} visible={false}>
        <planeGeometry args={[3.7, 2.3]} />
        <meshBasicMaterial color={COLORS[who]} transparent opacity={0.45} depthWrite={false} />
      </mesh>
    </group>
  )
}

export default function VideoBlock(props) {
  const far = window.innerWidth < 760 ? 7.8 : 6.5
  const [running, setRunning] = useState(() => !window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  return (
    <>
      <Scene camera={{ position: [0, 0, far], fov: 30 }}><Block {...props} running={running} /></Scene>
      <button type="button" className="pause" aria-label={running ? 'Pause the animation' : 'Play the animation'} onClick={() => setRunning(!running)}>
        {running ? <Pause size={18} /> : <Play size={18} />}
      </button>
    </>
  )
}
