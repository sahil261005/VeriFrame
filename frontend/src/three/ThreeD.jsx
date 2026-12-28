import { Component, Suspense, useEffect, useRef, useState } from 'react'

// some computers have no graphics chip that the browser can use. they get the flat version
const canDraw = Boolean(document.createElement('canvas').getContext('webgl2', { failIfMajorPerformanceCaveat: true }))

class Safe extends Component {
  state = { broken: false }
  static getDerivedStateFromError() { return { broken: true } }
  render() { return this.state.broken ? this.props.flat : this.props.children }
}

// loads a 3D part when you get close to it
export default function ThreeD({ className = '', flat = null, children }) {
  const box = useRef()
  const [near, setNear] = useState(false)
  useEffect(() => {
    const watcher = new IntersectionObserver(([entry]) => { if (entry.isIntersecting) setNear(true) }, { rootMargin: '300px' })
    watcher.observe(box.current)
    return () => watcher.disconnect()
  }, [])
  return (
    <div ref={box} className={`three ${className}`}>
      {canDraw && near ? <Safe flat={flat}><Suspense fallback={flat}>{children}</Suspense></Safe> : flat}
    </div>
  )
}
