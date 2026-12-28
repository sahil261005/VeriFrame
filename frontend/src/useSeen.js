import { useEffect, useRef, useState } from 'react'

// turns true when most of the element has been on the screen once
export function useSeen() {
  const ref = useRef()
  const [seen, setSeen] = useState(false)
  useEffect(() => {
    const watcher = new IntersectionObserver(([entry]) => { if (entry.isIntersecting) setSeen(true) }, { threshold: 0.6 })
    watcher.observe(ref.current)
    return () => watcher.disconnect()
  }, [])
  return [ref, seen]
}
