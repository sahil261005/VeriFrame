import { useEffect, useRef, useState } from 'react'
import { Canvas, useThree } from '@react-three/fiber'

function Wake() {
  const { invalidate, frameloop } = useThree()
  useEffect(() => { invalidate() }, [invalidate, frameloop])
  return null
}

// draws only when something changed, and nothing at all while the picture is off the screen
export default function Scene({ children, ...props }) {
  const canvas = useRef()
  const [visible, setVisible] = useState(true)
  useEffect(() => {
    const watcher = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting))
    watcher.observe(canvas.current)
    return () => watcher.disconnect()
  }, [])
  return (
    <Canvas ref={canvas} flat dpr={[1, 1.5]} frameloop={visible ? 'demand' : 'never'} {...props}>
      <Wake />
      {children}
    </Canvas>
  )
}
