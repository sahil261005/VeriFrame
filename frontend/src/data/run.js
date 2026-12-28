// one real run of the whole team on the example clip, recorded on 28 December 2026.
// the quotes are what the agents wrote, the times are seconds since the upload

export const NAMES = {
  lead: 'Lead investigator',
  source: 'Source and sound',
  face: 'Face specialist',
  generation: 'AI-generation specialist',
  motion: 'Motion specialist',
  skeptic: 'Skeptic',
  judge: 'Judge',
}

export const STEPS = [
  {
    who: 'lead',
    role: 'Looks at six frames and decides who gets the case. Every specialist gets its own question.',
    quote: 'The video depicts a woman giving a speech on a stage in front of an audience, featuring a mix of close-up shots and a wide shot of the venue.',
    note: 'It calls in three specialists. They all start at the same moment.',
  },
  {
    who: 'source',
    role: 'Reads the file for a signed label that says AI made it, and checks the sound. Fixed rules, no language model.',
    quote: 'The file has no signed credentials, which is normal and says nothing either way.',
    note: 'A valid AI label would close the case right here, in under half a second.',
  },
  {
    who: 'face',
    role: 'Zooms in on the face and runs a face-swap model on it.',
    quote: 'The facial structure, skin texture, and lighting are consistent across all shots, with no visible artifacts or signs of manipulation.',
    readings: [['Its opinion', 0.1], ['Face-swap model', 0.31]],
    note: 'It’s right that nobody swapped the face. The whole woman is made up.',
  },
  {
    who: 'generation',
    role: 'Watches the clip with sound. The model I trained gives it a second number.',
    quote: 'The lip-syncing and facial expressions appear natural and consistent throughout the clip.',
    readings: [['Its opinion', 0.35], ['The model I trained', 0.83]],
    note: 'Gemini falls for the clip. My model doesn’t.',
  },
  {
    who: 'motion',
    role: 'Compares neighbouring frames and measures how far every spot moves.',
    quote: 'Her lip movements and hand gestures appear unnatural and lack the fluidity of real human motion.',
    readings: [['Its opinion', 0.85]],
    note: 'But its own measurement found no sudden jumps.',
  },
  {
    who: 'skeptic',
    role: 'Tries to prove the others wrong, and may send one of them back.',
    quote: 'The generation specialist’s assessment of authenticity is contradicted by the high AI-video model score.',
    note: 'So the AI-generation specialist has to look again: “Does everything in this video move the way it would in reality?”',
  },
  {
    who: 'generation',
    again: 'generation',
    title: 'AI-generation specialist, second look',
    role: 'A stronger Gemini model watches the clip now. It isn’t told what the first one said.',
    readings: [['Second opinion', 0.69], ['Both looks together', 0.52]],
    note: 'This one is suspicious.',
  },
  {
    who: 'judge',
    role: 'Adds up what is left with fixed rules. There is no language model here, so nobody can talk it into something.',
    readings: [['The verdict', 0.91]],
    note: 'AI-generated. You can try the rules yourself further down.',
  },
]

export const RUN = {
  lead: [[0.3, 3.9]],
  source: [[3.9, 4]],
  face: [[3.9, 8.7]],
  generation: [[3.9, 9.2], [18.8, 46]],
  motion: [[3.9, 9.7]],
  skeptic: [[9.7, 18.8]],
  judge: [[46, 46.1]],
}
export const RUN_END = 46.1

// what the judge added up. the points are log odds, see backend/agents/judge.py
export const EVIDENCE = [
  { id: 'model', name: 'The model I trained', points: 1.25, color: 'generation' },
  { id: 'generation', name: 'AI-generation specialist', points: 0.83, color: 'generation' },
  { id: 'motion', name: 'Motion specialist', points: 0.22, color: 'motion' },
]
export const scoreOf = (points) => 1 / (1 + Math.exp(-points))
export const verdictOf = (score) => (score >= 0.7 ? 'AI-generated' : score < 0.35 ? 'Authentic' : 'Uncertain')

// the frames they used, out of 240. the motion specialist takes 8 in a row from where it starts
export const FRAMES = {
  0: ['lead', 'generation', 'face', 'motion'],
  40: ['lead'],
  60: ['generation'],
  80: ['lead', 'face', 'motion'],
  120: ['lead', 'generation'],
  160: ['lead', 'face', 'motion'],
  180: ['generation'],
  200: ['lead'],
}
