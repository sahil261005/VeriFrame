import CLIPS from './clips.json'

// the 319 clips I kept out of the training, as squeezed copies. the scores are from training/round2/test_scores.csv,
// moved so that 0 is the line between real and AI (5% of all real clips are over it, before and after training)
export { CLIPS }

const EDGE = 7.2 // very high and very low scores get closer to each other here, so that nobody falls off

// where every card stands. x is the score, clips with nearly the same score stand behind each other
export function placesOf(when, unit, space) {
  const lanes = { true: [], false: [] }
  const places = []
  CLIPS.map((clip, i) => [clip[when], clip.ai, i]).sort((a, b) => a[0] - b[0]).forEach(([score, ai, i]) => {
    const x = Math.tanh(score / 5) * EDGE * unit
    const free = lanes[ai].findIndex((last) => x - last >= space)
    const lane = free < 0 ? lanes[ai].length : free
    lanes[ai][lane] = x
    places[i] = { x, lane }
  })
  return places
}

export function countOf(when) {
  const over = CLIPS.filter((clip) => clip[when] > 0)
  return { caught: over.filter((clip) => clip.ai).length, accused: over.filter((clip) => !clip.ai).length }
}
