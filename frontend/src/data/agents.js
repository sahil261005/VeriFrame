// what every agent does in every check, see backend/agents/team.py
export const AGENTS = [
  { id: 'lead', job: 'Looks at the video first, picks the specialists it needs and writes one question for each.', tools: 'Six frames of the whole clip', brain: 'Gemini' },
  { id: 'generation', job: 'Was this made by an AI generator like Sora, Veo or Kling?', tools: 'The clip with sound, the model I trained, zoom, film grain', brain: 'Gemini and my model' },
  { id: 'face', job: 'Does this face belong to this person? Looks for seams, wrong light and features that slide.', tools: 'Close-ups of the face, a face-swap model', brain: 'Gemini and a ready-made model' },
  { id: 'motion', job: 'Does everything move the way it would in reality? Also looks for cuts and repeated parts.', tools: 'Eight neighbouring frames at a time, optical flow', brain: 'Gemini and OpenCV' },
  { id: 'source', job: 'Does the file say where it comes from? Checks the signed label and the sound.', tools: 'C2PA credentials, sound track', brain: 'Fixed rules' },
  { id: 'skeptic', job: 'Tries to prove the others wrong and can send one of them back for a second look.', tools: 'All claims next to all measurements', brain: 'Gemini' },
  { id: 'judge', job: 'Turns what is left into points and gives the verdict.', tools: 'A points table, with a limit per agent', brain: 'Fixed rules' },
]
