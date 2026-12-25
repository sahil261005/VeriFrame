// score bar with the same cutoffs the judge uses (backend/agents/judge.py)
// under 0.35 can be authentic, 0.35 to 0.70 is uncertain, 0.70 and up is some kind of fake
const CUTS = [0.35, 0.7];
const OLD_CUTS = [0.3, 0.48];  // for reports from before the agent team

const short = (c) => c.toFixed(2).slice(1);

function ThresholdMeter({ score, color, compact = false, old = false }) {
  const cuts = old ? OLD_CUTS : CUTS;
  const pct = Math.max(0, Math.min(1, score)) * 100;
  return (
    <div>
      <div className="meter" style={compact ? { height: '6px' } : undefined}>
        <div className="meter-fill" style={{ width: `${Math.max(pct, 1.5)}%`, background: color }} />
        {cuts.map((c) => <div key={c} className="meter-tick" style={{ left: `${c * 100}%` }} />)}
      </div>
      {!compact && (
        <div className="meter-scale">
          <span style={{ left: 0 }}>0</span>
          {cuts.map((c) => <span key={c} style={{ left: `${c * 100}%` }}>{short(c)}</span>)}
          <span style={{ left: '100%' }}>1</span>
        </div>
      )}
    </div>
  );
}

export default ThresholdMeter;
