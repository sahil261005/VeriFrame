const VERDICTS = [
  ['AI-generated', 'fake', 'The whole clip comes out of a generator like Sora, Veo or Kling. Nobody ever filmed it.', 'AI-generation specialist, my model'],
  ['Face swap', 'fake', 'The video is real, but the face in it belongs to somebody else.', 'Face specialist, face-swap model'],
  ['Altered', 'fake', 'A real video was cut, repeated or painted over.', 'Motion specialist'],
  ['Authentic', 'real', 'The agents looked at it from every side and nothing points to a fake.', 'All of them together'],
  ['Uncertain', 'unsure', 'The evidence points both ways. Then it says so and doesn’t guess.', 'The judge'],
]

export default function Verdicts() {
  return (
    <section className="wrap">
      <div className="heading">
        <h2>One video, five possible answers</h2>
        <p>
          A fake isn&rsquo;t always completely fake. The team asks three separate questions, because the real background in a
          face swap would otherwise hide the swapped face.
        </p>
      </div>
      <dl className="verdicts">
        {VERDICTS.map(([name, tone, meaning, who]) => (
          <div key={name} className={tone}>
            <dt>{name}</dt>
            <dd>{meaning}</dd>
            <dd>{who}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}
