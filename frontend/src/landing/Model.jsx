import Sorting from './Sorting'
import Steps from './Steps'
import Look from './Look'

export default function Model() {
  return (
    <section id="model" className="wrap">
      <div className="heading">
        <h2>I fine-tuned my own detector for AI video</h2>
        <p>
          Gemini can describe a video very well, but it misses many of the fine traces that video generators leave behind. So I took an open vision model with 22 million weights that knew AI pictures, and trained it further on
          video. The agents use it as a tool.
        </p>
      </div>
      <Sorting />
      <h3 className="steps-title">How I trained it</h3>
      <Steps />
      <Look />
      <div className="split helped">
        <div>
          <h3>Does it hold up on videos from somewhere else?</h3>
          <p>
            I tested the finished model on 251 videos, 126 AI-made and 125 real, and it got 211 of them right. 201 of the
            videos come from a collection that has nothing to do with my training clips. I also used those to decide on the
            half and half mix.
          </p>
          <p>
            My own 50 are the easier part. None of them was in the training, but nine were made from the same prompt as a
            training clip. Copies from a messenger app are the hardest, and that&rsquo;s why the model is one voice in a team
            and not the whole detector.
          </p>
        </div>
        <table>
          <thead><tr><td /><th scope="col">Got right</th></tr></thead>
          <tbody>
            <tr><th scope="row">201 videos from elsewhere</th><td>162</td></tr>
            <tr><th scope="row">The same 201 after a messenger app</th><td>134</td></tr>
            <tr><th scope="row">My own 50 test videos</th><td>49</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  )
}
