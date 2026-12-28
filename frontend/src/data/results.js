// the learning curve, copied from training/round2/training_history.csv
export const EPOCHS = [
  { clean: 0.775, copies: 0.703 },
  { clean: 0.951, copies: 0.942 },
  { clean: 0.958, copies: 0.949 },
  { clean: 0.964, copies: 0.954 },
  { clean: 0.964, copies: 0.953 },
  { clean: 0.963, copies: 0.952 },
  { clean: 0.963, copies: 0.952 },
]

// the test on 86 videos that the team was not tuned on (25 December 2026, an earlier version of the team).
// fake = the team said AI, unsure = uncertain, real = authentic
export const TEST = [
  { name: 'AI-made', total: 42, fake: 31, unsure: 5, real: 6, text: '31 caught, 5 unsure, 6 missed' },
  { name: 'Real', total: 44, real: 31, unsure: 10, fake: 3, text: '31 cleared, 10 unsure, 3 wrongly accused' },
]
