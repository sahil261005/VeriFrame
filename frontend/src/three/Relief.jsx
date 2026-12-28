import { useMemo } from 'react'
import { useFrame, useLoader, useThree } from '@react-three/fiber'
import { BoxGeometry, Color, Float32BufferAttribute, PlaneGeometry, SRGBColorSpace, TextureLoader } from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import Scene from './Scene'
import { ease, useTilt } from './useTilt'
import { LOOK } from '../data/look'

const paint = (shape, color) => shape.setAttribute('color', new Float32BufferAttribute(Array(shape.attributes.position.count).fill([color.r, color.g, color.b]).flat(), 3))

// one block per tile, as high as the tile matters, with its piece of the picture on top.
// all blocks are put into one shape, so the graphics chip only has two things to draw
function build() {
  const blocks = [], tops = []
  LOOK.forEach((row, r) => [...row].forEach((digit, c) => {
    const height = 0.1 + digit * 0.55
    const block = new BoxGeometry(1, 1, height).translate(c - 11.5, 11.5 - r, height / 2)
    const top = new PlaneGeometry(1, 1).translate(c - 11.5, 11.5 - r, height + 0.01)
    const { uv } = top.attributes
    for (let k = 0; k < 4; k++) uv.setXY(k, (c + uv.getX(k)) / 24, (23 - r + uv.getY(k)) / 24)
    paint(block, new Color('#40312d').lerp(new Color('#ff6a4a'), digit / 6))
    paint(top, new Color('#fff').multiplyScalar(0.5 + digit * 0.15))
    blocks.push(block)
    tops.push(top)
  }))
  return [mergeGeometries(blocks), mergeGeometries(tops)]
}

function Tiles({ up }) {
  const picture = useLoader(TextureLoader, '/film/look.webp')
  const [blocks, tops] = useMemo(() => build(), [])
  const invalidate = useThree((state) => state.invalidate)
  const group = useTilt(-0.75, 0, 0.1)
  useFrame((_, delta) => {
    if (ease(group.current.scale, 'z', up ? 1 : 0.02, delta / 2)) invalidate()
  })
  return (
    <>
      <ambientLight intensity={1.4} />
      <directionalLight position={[-6, -4, 10]} intensity={2} />
      <group ref={group} rotation={[-0.75, 0, 0]} scale={[1, 1, 0.02]}>
        <mesh geometry={blocks}><meshLambertMaterial vertexColors polygonOffset polygonOffsetFactor={2} polygonOffsetUnits={2} /></mesh>
        <mesh geometry={tops}><meshBasicMaterial map={picture} map-colorSpace={SRGBColorSpace} vertexColors /></mesh>
      </group>
    </>
  )
}

export default function Relief({ up }) {
  return <Scene camera={{ position: [0, 0, 56], fov: 24, near: 20, far: 100 }}><Tiles up={up} /></Scene>
}
