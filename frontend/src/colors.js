// one colour per agent. index.css has the same ones for the text
export const COLORS = {
  lead: '#f4efe7',
  generation: '#ffb347',
  face: '#ff7a8a',
  motion: '#5cc4ff',
  source: '#7fe0a0',
  skeptic: '#b9a2ff',
  judge: '#e8c98a',
}

// which agent a line of the judge belongs to
export function agentOf(source) {
  if (/face/i.test(source)) return 'face'
  if (/motion/i.test(source)) return 'motion'
  if (/label|sound/i.test(source)) return 'source'
  return 'generation'
}
