const QUESTIONS = [
  ['Why seven agents and not one long prompt?', 'Because they can disagree. Every specialist gets one question and its own tools, and the skeptic compares what they say with what was measured. In my test the team reached an AUC of 0.93. Gemini alone, with one prompt, got 0.83.'],
  ['What happens to my video?', 'It is deleted from the server as soon as the check is done. The report keeps small pictures of the frames that were checked. The agents run on Google’s Gemini, so the clip is sent there during the check. If Gemini is down, a few frames go to Groq.'],
  ['Why does it sometimes say “uncertain”?', 'Between 35 and 70 points the evidence isn’t strong enough for either side. I’d rather have it say that than call a real video fake.'],
  ['What can’t it do yet?', 'I haven’t measured how well it finds face swaps and edited videos, only AI-made ones. New generators appear every few months, so the model will need fresh training clips.'],
  ['What does it cost to run?', 'Nothing so far. The agents use the free limits of Gemini and Groq, and everything else was built to fit on a free server with 512 MB of memory.'],
]

export default function Questions() {
  return (
    <section className="wrap split questions">
      <h2>Questions you might have</h2>
      <div>
        {QUESTIONS.map(([question, answer]) => (
          <details key={question}><summary>{question}</summary><p>{answer}</p></details>
        ))}
      </div>
    </section>
  )
}
