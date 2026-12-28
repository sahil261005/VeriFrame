import { useEffect, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { MathUtils } from 'three'

// moves a value softly to its target and says if it is still on the way
export function ease(object, key, target, delta, speed = 6) {
  object[key] = MathUtils.damp(object[key], target, speed, Math.min(delta, 0.05))
  return Math.abs(object[key] - target) > 0.001
}

// turns a group a little towards the mouse
export function useTilt(x, y, amount = 0.12, speed = 6) {
  const group = useRef()
  const mouse = useRef([0, 0])
  const invalidate = useThree((state) => state.invalidate)
  useEffect(() => {
    const move = (event) => {
      mouse.current = [event.clientX / window.innerWidth - 0.5, event.clientY / window.innerHeight - 0.5]
      invalidate()
    }
    window.addEventListener('pointermove', move)
    return () => window.removeEventListener('pointermove', move)
  }, [invalidate])
  useFrame((_, delta) => {
    const a = ease(group.current.rotation, 'y', y + mouse.current[0] * amount * 2, delta, speed)
    const b = ease(group.current.rotation, 'x', x + mouse.current[1] * amount, delta, speed)
    if (a || b) invalidate()
  })
  return group
}
