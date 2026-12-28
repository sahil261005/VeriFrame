import { Link, useLocation, useNavigate } from 'react-router-dom'
import { authService } from './api'

// a few frames of a video, seen from the side
function Mark() {
  return (
    <svg className="mark" viewBox="0 0 30 24" aria-hidden="true">
      {[0, 1, 2, 3].map((i) => <path key={i} d={`M${2 + i * 5.4} ${5.5 - i * 1.1}l8.6 -3v16l-8.6 3z`} opacity={1 - i * 0.24} />)}
    </svg>
  )
}

export default function Nav() {
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const signOut = () => {
    authService.logout()
    navigate('/login')
  }
  return (
    <header className="nav wrap">
      <Link to="/" className="logo"><Mark />VeriFrame</Link>
      {pathname === '/' && (
        <nav aria-label="On this page">
          <a href="#team">The team</a>
          <a href="#model">The model</a>
          <a href="#results">Results</a>
        </nav>
      )}
      <div className="nav-end">
        {authService.isAuthenticated()
          ? <button type="button" className="text-button" title={authService.getUserEmail()} onClick={signOut}>Sign out</button>
          : pathname !== '/login' && <Link to="/login" className="text-button">Sign in</Link>}
        {!/^\/(scan|login|register)/.test(pathname) && <Link to="/scan" className="button small">Check a video</Link>}
      </div>
    </header>
  )
}
