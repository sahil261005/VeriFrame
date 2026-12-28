// one opinion as a bar
export default function Reading({ label, value, color }) {
  return (
    <div className="reading" style={{ '--color': color, '--value': value }}>
      <span>{label}</span><i aria-hidden="true" /><strong>{Math.round(value * 100)}% fake</strong>
    </div>
  )
}
