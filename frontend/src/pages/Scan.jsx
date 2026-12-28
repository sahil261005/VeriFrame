import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Upload, X } from 'lucide-react'
import { analysisService } from '../api'
import { useTitle } from '../useTitle'
import { openVideo } from '../openVideo'

// have to match the limits in the backend
const MAX_MB = 50
const MAX_SECONDS = 30
const MAX_PIXELS = 3700000
const TYPES = ['mp4', 'mov', 'avi', 'webm']

function problemWith(file) {
  const type = file.name.split('.').pop().toLowerCase()
  const size = file.size / 1024 / 1024
  if (!TYPES.includes(type)) return `Files of the type .${type} don’t work here. Use an MP4, MOV, AVI or WebM video.`
  if (size > MAX_MB) return `This video has ${size.toFixed(0)} MB, the limit is ${MAX_MB} MB. Cut it shorter or save it smaller.`
}

export default function Scan() {
  useTitle('Check a video')
  const navigate = useNavigate()
  const input = useRef()
  const [file, setFile] = useState(null)
  const [info, setInfo] = useState('')
  const [preview, setPreview] = useState('')
  const [error, setError] = useState('')
  const [sending, setSending] = useState(false)
  const [over, setOver] = useState(false)

  const clear = () => {
    URL.revokeObjectURL(preview)
    setPreview('')
    setFile(null)
    setInfo('')
  }

  const take = async (chosen) => {
    clear()
    const problem = problemWith(chosen)
    setError(problem || '')
    if (problem) return
    setFile(chosen)
    const size = `${(chosen.size / 1024 / 1024).toFixed(1)} MB`
    setInfo(size)
    try {
      const video = await openVideo(chosen)
      if (video.seconds > MAX_SECONDS + 0.1) {
        setFile(null)
        return setError(`This video is ${Math.round(video.seconds)} seconds long, the limit is ${MAX_SECONDS}. Cut out the part you want to check.`)
      }
      if (video.width * video.height > MAX_PIXELS) {
        setFile(null)
        return setError(`This video has ${video.width} × ${video.height} pixels, the limit is 1440p. Save it in a smaller size.`)
      }
      setPreview(video.src)
      setInfo(`${video.seconds.toFixed(1)} seconds, ${video.width} × ${video.height}, ${size}`)
    } catch {
      setInfo(`${size}. Your browser can’t show this file, but the team can still check it.`)
    }
  }

  // you can drop the file anywhere in the window
  const latest = useRef(take)
  useEffect(() => { latest.current = take })
  useEffect(() => {
    const drag = (event) => { event.preventDefault(); setOver(true) }
    const leave = (event) => { if (!event.relatedTarget) setOver(false) }
    const drop = (event) => {
      event.preventDefault()
      setOver(false)
      if (event.dataTransfer.files[0]) latest.current(event.dataTransfer.files[0])
    }
    window.addEventListener('dragover', drag)
    window.addEventListener('dragleave', leave)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragover', drag)
      window.removeEventListener('dragleave', leave)
      window.removeEventListener('drop', drop)
    }
  }, [])

  const send = async () => {
    setError('')
    setSending(true)
    try {
      const { id } = await analysisService.uploadVideo(file)
      navigate(`/scan/${id}`)
    } catch (err) {
      const detail = err.response?.data?.detail
      setError(typeof detail === 'string' ? detail : 'The upload didn’t get through. Check your connection and try again.')
      setSending(false)
    }
  }

  return (
    <main className="page">
      <div className="narrow">
        <h1>{file ? 'Ready to check' : 'Check a video'}</h1>
        {error && <p className="problem" role="alert">{error}</p>}
        <input ref={input} type="file" hidden accept={TYPES.map((type) => `.${type}`).join()} onChange={(e) => { if (e.target.files[0]) take(e.target.files[0]); e.target.value = '' }} />
        {file ? (
          <>
            {preview && <video className="preview" src={preview} controls muted playsInline />}
            <p className="file"><strong>{file.name}</strong><span>{info}</span></p>
            <div className="row">
              <button type="button" className="button" onClick={send} disabled={sending}>{sending ? 'Uploading' : 'Check this video'}</button>
              <button type="button" className="text-button" onClick={clear} disabled={sending}><X size={16} aria-hidden="true" /> Take another one</button>
            </div>
          </>
        ) : (
          <div className={`drop ${over ? 'over' : ''}`}>
            <p className="lead">{over ? 'Let go to add it' : 'Drop your video here'}</p>
            <button type="button" className="button" onClick={() => input.current.click()}><Upload size={17} aria-hidden="true" /> Choose a video</button>
            <p>MP4, MOV, AVI or WebM, up to {MAX_SECONDS} seconds, {MAX_MB} MB and 1440p</p>
          </div>
        )}
        <p className="note">
          Google Gemini helps the agents look at your video, so don&rsquo;t upload anything private. The file is deleted as soon as the
          team is done. Only the report and a few frames stay.
        </p>
      </div>
    </main>
  )
}
