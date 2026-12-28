import { lazy } from 'react'
import ThreeD from '../three/ThreeD'
import { useSeen } from '../useSeen'

const Relief = lazy(() => import('../three/Relief'))

export default function Look() {
  const [box, seen] = useSeen()
  return (
    <div className="split look">
      <figure ref={box}>
        <ThreeD flat={<img src="/film/tiles.webp" alt="The stage as a relief of tiles. The speaker stands out most." />}><Relief up={seen} /></ThreeD>
        <figcaption>Frame 120 of the clip above, measured with the model that runs in the app.</figcaption>
      </figure>
      <div>
        <h3>What it looks at</h3>
        <p>
          The model cuts a frame into 576 tiles and compares every tile with all the others. To see which ones it cares
          about, I covered one spot after the other and checked how far the AI score fell. The higher a tile stands, the
          more it counts.
        </p>
        <p>
          The tiny speaker on the stage stands out by far the most. After her come the dark edge of the hall and parts of the
          crowd in the front left. The beams of light hardly count.
        </p>
      </div>
    </div>
  )
}
