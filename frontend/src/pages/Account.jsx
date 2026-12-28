import { useState } from 'react'
import { Link } from 'react-router-dom'
import { authService } from '../api'
import { useTitle } from '../useTitle'

// validation errors come back as a list, the others as one sentence
function explain(error, otherwise) {
  const detail = error.response?.data?.detail
  if (!error.response) return 'The server doesn’t answer. It may be waking up, try again in a minute.'
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join(', ')
  return typeof detail === 'string' ? detail : otherwise
}

function Field({ id, label, hint, ...props }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input id={id} name={id} required aria-describedby={hint && `${id}-hint`} {...props} />
      {hint && <small id={`${id}-hint`}>{hint}</small>}
    </div>
  )
}

function Door({ title, text, action, busy, send, children, other }) {
  useTitle(title)
  const [error, setError] = useState('')
  const [waiting, setWaiting] = useState(false)
  const submit = async (event) => {
    event.preventDefault()
    const { email, password, confirm } = Object.fromEntries(new FormData(event.currentTarget))
    if (confirm !== undefined && confirm !== password) return setError('The two passwords are not the same.')
    setError('')
    setWaiting(true)
    try {
      await send(email, password)
      window.location.href = '/scan'
    } catch (err) {
      setError(explain(err, 'That didn’t work. Try again.'))
      setWaiting(false)
    }
  }
  return (
    <main className="page">
      <form className="narrow" onSubmit={submit}>
        <h1>{title}</h1>
        <p>{text}</p>
        {error && <p className="problem" role="alert">{error}</p>}
        {children}
        <button type="submit" className="button" disabled={waiting}>{waiting ? busy : action}</button>
        <p>{other}</p>
      </form>
    </main>
  )
}

export function Login() {
  return (
    <Door title="Sign in" text="Then the team can start on your video." action="Sign in" busy="Signing in" send={authService.login}
      other={<>New here? <Link to="/register">Create an account</Link></>}>
      <Field id="email" label="Email" type="email" autoComplete="email" />
      <Field id="password" label="Password" type="password" autoComplete="current-password" />
    </Door>
  )
}

export function Register() {
  return (
    <Door title="Create an account" text="It’s free, and your reports stay yours." action="Create account" busy="Creating account" send={authService.register}
      other={<>Already have one? <Link to="/login">Sign in</Link></>}>
      <Field id="email" label="Email" type="email" autoComplete="email" />
      <Field id="password" label="Password" type="password" autoComplete="new-password" minLength={8} hint="At least 8 characters" />
      <Field id="confirm" label="Password again" type="password" autoComplete="new-password" />
    </Door>
  )
}
