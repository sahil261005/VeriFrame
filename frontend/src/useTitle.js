import { useEffect } from 'react'

export function useTitle(title) {
  useEffect(() => {
    document.title = `${title} | VeriFrame`
    if (!window.location.hash) window.scrollTo(0, 0)
  }, [title])
}
