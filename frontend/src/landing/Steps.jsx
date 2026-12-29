import Curve from './Curve'

const CODE = `# half the real label, half the teacher's score
target = 0.5 * teacher_score + 0.5 * label
output = model(images)[:, 0]
loss = F.binary_cross_entropy_with_logits(output, target)`

const SIZES = [['The teacher', 1200], ['My model', 87], ['My model, shrunk', 23]]

const STEPS = [
  {
    title: 'Collect 1,579 clips',
    text: '792 AI clips from almost 40 generators and versions, and 787 real ones: dashcams, NASA, home videos, screen recordings, old films. I kept 319 of them out of the training to check it. Out of every clip I took four pictures.',
    show: <img src="/film/clips.webp" alt="Small pictures of 72 of the clips: people, animals, streets, space and cartoons" width="1800" height="1000" loading="lazy" />,
  },
  {
    title: 'Ruin every clip once',
    text: 'Videos that get passed around are small and blurry, and that wipes out the traces a detector needs. So every clip is in there twice, once clean and once squeezed. That makes more than 12,600 pictures.',
    show: (
      <>
        <img src="/film/squeezed.webp" alt="The fur of a tiger, sharp on the left and washed out on the right" width="1168" height="400" loading="lazy" />
        <figcaption>The same spot of an AI-made tiger, clean and squeezed. The fine hairs are gone.</figcaption>
      </>
    ),
  },
  {
    title: 'Let a bigger model teach',
    text: 'The best detector I found has 304 million weights, far too big for a free server. So it became the teacher: my model learns the right answer, and also how sure the big one was. This is called knowledge distillation.',
    show: <pre><code>{CODE}</code></pre>,
  },
  {
    title: 'Train for six rounds',
    text: 'That took 41 minutes on a free cloud GPU. The first round already brings most of the gain. After the third it didn’t get any better, so I kept the model from round three.',
    show: <Curve />,
  },
  {
    title: 'Mix old and new',
    text: 'On clips from other places the trained model got worse. It had forgotten something. The average of the old and the new weights keeps both, and it beats each of them.',
    show: (
      <table>
        <thead><tr><td>AUC on 201 new videos</td><th scope="col">Clean</th><th scope="col">After a messenger</th></tr></thead>
        <tbody>
          <tr><th scope="row">Original model</th><td>0.855</td><td>0.780</td></tr>
          <tr><th scope="row">Trained model</th><td>0.813</td><td>0.756</td></tr>
          <tr className="best"><th scope="row">Half and half</th><td>0.873</td><td>0.814</td></tr>
        </tbody>
      </table>
    ),
  },
  {
    title: 'Shrink it to 23 MB',
    text: 'Every weight is stored in 8 bits, not 32, so the file gets 74% smaller. Now it fits next to everything else on a server with 512 MB of memory.',
    show: (
      <ul className="sizes">
        {SIZES.map(([name, mb]) => <li key={name}><span>{name}</span><i style={{ width: `${(mb / 1200) * 100}%` }} /><strong>{mb.toLocaleString('en')} MB</strong></li>)}
      </ul>
    ),
  },
]

export default function Steps() {
  return (
    <ol className="steps">
      {STEPS.map(({ title, text, show }, i) => (
        <li key={title}>
          <div>
            <h3><span>{i + 1}</span>{title}</h3>
            <p>{text}</p>
          </div>
          <figure>{show}</figure>
        </li>
      ))}
    </ol>
  )
}
