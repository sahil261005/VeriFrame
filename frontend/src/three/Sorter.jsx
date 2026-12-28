import { useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import { useFrame, useLoader, useThree } from '@react-three/fiber'
import { BoxGeometry, InstancedBufferAttribute, MathUtils, Object3D, Sphere, SRGBColorSpace, TextureLoader, Vector3 } from 'three'
import Scene from './Scene'
import { useTilt } from './useTilt'
import { CLIPS, placesOf } from '../data/clips'

const WIDTH = 0.58, HEIGHT = 0.3625, ROW = 0.27 // the rows stand behind each other like seats
const FLOOR = { real: '#1b2b2a', ai: '#30221f' }
const FLY = 0.8 // seconds one card is in the air
const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches

// cards.webp has all clips, 20 in a row and 16 rows. the edge of every picture is orange for AI and green for real
function makeCard() {
  const card = new BoxGeometry(WIDTH, HEIGHT, 0.04)
  const { uv } = card.attributes
  for (let k = 0; k < uv.count; k++) if (k < 16 || k > 19) uv.setXY(k, 0.01, 0.01) // the other sides only get the colour of the edge
  card.setAttribute('cell', new InstancedBufferAttribute(new Float32Array(CLIPS.flatMap((_, i) => [i % 20, 15 - Math.floor(i / 20)])), 2))
  return card
}

// all cards are drawn in one go, this gives every card its own picture
function ownPicture(shader) {
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', '#include <common>\nattribute vec2 cell;')
    .replace('#include <uv_vertex>', '#include <uv_vertex>\nvMapUv = (vMapUv + cell) / vec2(20.0, 16.0);')
}

const helper = new Object3D()

function Cards({ when, picked, onPick, onCount }) {
  const { size, invalidate } = useThree()
  const narrow = size.width < 700
  const unit = narrow ? 0.42 : 1
  // where the floor starts at the back and ends in front. on a phone it is narrow and long
  const [back, front] = narrow ? [-10, 7.6] : [-6.9, 5.2]
  const middle = (back + front) / 2, long = front - back
  const side = narrow ? 3.6 : 7.9

  const sheet = useLoader(TextureLoader, '/film/cards.webp')
  const card = useMemo(() => makeCard(), [])
  const targets = useMemo(() => {
    const places = placesOf(when, unit, narrow ? 0.36 : 0.52)
    // AI clips stand in front, real ones behind them. a long queue moves closer together so that it stays on the floor
    const rowOf = (ai, space) => Math.min(ROW, space / Math.max(...places.filter((_, i) => CLIPS[i].ai === ai).map(({ lane }) => lane)))
    const ai = rowOf(true, front - 1), real = rowOf(false, -back - 0.8)
    return places.map(({ x, lane }, i) => ({ x, z: (CLIPS[i].ai ? 0.6 + lane * ai : -0.4 - lane * real) + x * 0.01 }))
  }, [when, unit, narrow, back, front])

  // at the start all cards lie in one pile in the middle
  const cards = useRef(CLIPS.map((_, i) => ({ x: 0, z: 0, y: i * 0.004, up: 0, from: { x: 0, z: 0 }, wait: 0 })))
  const clock = useRef(0)
  const mesh = useRef()
  const group = useTilt(0, 0, 0.05)

  // the cards don't start together, a wave runs from left to right
  useEffect(() => {
    clock.current = still ? 99 : 0
    cards.current.forEach((one, i) => {
      one.from = { x: one.x, z: one.z }
      one.wait = ((one.x / unit + 7.2) / 14.4) * 0.9 + (i % 9) * 0.05
    })
    invalidate()
  }, [targets, unit, invalidate])

  useLayoutEffect(() => { mesh.current.boundingSphere = new Sphere(new Vector3(0, 0, middle), 30) }, [middle])

  const counted = useRef('')
  useFrame(({ camera }, delta) => {
    const far = narrow ? 43 : 28.5
    camera.position.set(0, far * 0.78, middle + far * 0.63)
    camera.lookAt(0, 0, middle)

    clock.current += Math.min(delta, 0.05)
    let moving = false, caught = 0, accused = 0
    cards.current.forEach((one, i) => {
      const { x, z } = targets[i]
      const way = MathUtils.smoothstep(clock.current - one.wait, 0, FLY)
      const trip = Math.hypot(x - one.from.x, z - one.from.z)
      one.x = MathUtils.lerp(one.from.x, x, way)
      one.z = MathUtils.lerp(one.from.z, z, way)
      one.up = MathUtils.damp(one.up, i === picked ? 1 : 0, 9, Math.min(delta, 0.05))
      // the further a card has to go, the higher it flies. it turns over once on the way
      const jump = Math.sin(way * Math.PI) * Math.min(1.8, trip * 0.3)
      helper.position.set(one.x, HEIGHT / 2 + jump + one.up * 0.5, one.z + one.up * 0.3)
      helper.rotation.set(-0.4 - (trip > 0.8 ? way * Math.PI * 2 : 0), 0, 0)
      helper.scale.setScalar(1 + one.up * 1.6)
      helper.updateMatrix()
      mesh.current.setMatrixAt(i, helper.matrix)
      moving = moving || way < 1 || Math.abs(one.up - (i === picked ? 1 : 0)) > 0.002
      if (one.x > 0.0001) { if (CLIPS[i].ai) caught++; else accused++ }
    })
    mesh.current.instanceMatrix.needsUpdate = true
    if (counted.current !== `${caught} ${accused}`) {
      counted.current = `${caught} ${accused}`
      onCount({ caught, accused })
    }
    if (moving) invalidate()
  })

  const floor = { rotation: [-Math.PI / 2, 0, 0] }
  return (
    <group ref={group}>
      <mesh position={[-side / 2, 0, middle]} {...floor}><planeGeometry args={[side, long]} /><meshBasicMaterial color={FLOOR.real} /></mesh>
      <mesh position={[side / 2, 0, middle]} {...floor}><planeGeometry args={[side, long]} /><meshBasicMaterial color={FLOOR.ai} /></mesh>
      <mesh position={[0, 0.01, middle]} {...floor}><planeGeometry args={[0.06, long]} /><meshBasicMaterial color="#f4efe7" /></mesh>
      <instancedMesh ref={mesh} args={[card, null, CLIPS.length]} frustumCulled={false}
        onPointerMove={(event) => { event.stopPropagation(); onPick(event.instanceId) }} onPointerOut={() => onPick(null)}>
        <meshBasicMaterial map={sheet} map-colorSpace={SRGBColorSpace} onBeforeCompile={ownPicture} />
      </instancedMesh>
    </group>
  )
}

export default function Sorter(props) {
  return <Scene camera={{ fov: 21, near: 10, far: 90 }}><Cards {...props} /></Scene>
}
