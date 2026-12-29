import * as T from 'three';
import type { SceneDefinition } from '../types';
import { amber, cyan, mint, slate, violet } from '../world';

// Fixed draws across parameter changes isolate the effect of μ, σ and K.
function gaussianSequence() {
  let state = 20261229;
  function uniform() {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state + 0.5) / 2 ** 32;
  }
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
}
const percent = (v: number) => (v * 100).toFixed(0) + '%';

export const monteCarlo: SceneDefinition = {
  type: 'monte-carlo-paths-3d', label: 'Monte Carlo paths',
  description: 'Run geometric Brownian paths in parallel and inspect terminal call payoffs.',
  defaultParams: { volatility: 0.25, drift: 0.05, strike: 100, numPaths: 48 },
  annotations: [
    { label: 'GPU lanes', detail: 'Each lane samples one GBM path from S₀ = 100 over one year.', color: cyan },
    { label: 'Strike K', detail: 'The plane marks the strike, held constant over time.', color: amber },
    { label: 'Call payoff', detail: 'At T, each bar above K is worth max(Sₜ − K, 0). Slate marks zero.', color: mint },
  ],
  controls: [
    { key: 'volatility', label: 'Volatility σ', min: 0, max: 0.8, step: 0.01, format: percent },
    { key: 'drift', label: 'Drift μ', min: -0.3, max: 0.4, step: 0.01, format: percent },
    { key: 'strike', label: 'Strike K', min: 50, max: 180 },
    { key: 'numPaths', label: 'GPU paths', min: 32, max: 64 },
  ],
  seconds: 6, view: [7, 7, 15],
  build(w, { volatility: sigma, drift: mu, strike, numPaths, steps = 48 }) {
    const normal = gaussianSequence(), dt = 1 / steps;
    const prices = Array.from({ length: numPaths }, () => {
      let s = 100;
      return [s, ...Array.from({ length: steps }, () => s *= Math.exp((mu - sigma * sigma / 2) * dt + sigma * Math.sqrt(dt) * normal()))];
    });
    const low = Math.min(80, strike, ...prices.flat()), high = Math.max(120, strike, ...prices.flat());
    const y = (s: number) => 0.2 + 6.3 * (s - low) / (high - low);
    const ky = y(strike);
    w.box([0, ky, 0], [12, 0.022, 8], amber, undefined, 0.1);
    w.cage([0, ky, 0], [12, 0.03, 8], amber);
    w.label([-6.05, ky + 0.32, 4.1], 'K = ' + strike, '#fcd34d');
    w.label([-6.2, 0, -4.5], 't = 0');
    w.label([6.25, 0, -4.5], 'T = 1 yr');
    w.label([0, 0, 4.32], 'TIME →');
    w.label([-6.4, 6.7, -3.6], '↑ PRICE');
    w.label([6.75, 0, 3.65], 'LANE ↘');
    let itm = 0, total = 0, tick = 0;
    const paths = prices.map((series, i) => {
      const z = 8 * ((i + 0.5) / numPaths - 0.5);
      const points = series.map((price, j) => new T.Vector3(-6 + 12 * j / steps, y(price), z));
      const terminal = series[steps], payoff = Math.max(0, terminal - strike);
      if (payoff > 0) itm++;
      total += payoff;
      const info = () => `GPU lane ${i} · t = ${(tick / steps).toFixed(2)}\nS(t) = ${series[tick].toFixed(2)}\nS(T) = ${terminal.toFixed(2)}  ·  payoff ${payoff.toFixed(2)}`;
      const color = i % 4 === 0 ? violet : cyan;
      w.line(points, color, 0.21, info);
      const path = w.line(points, color, 0.78, info);
      const h = Math.max(0.045, y(terminal) - ky);
      w.box([6.32, ky + h / 2, z], [0.43, h, 6.8 / numPaths], payoff ? mint : slate, info);
      return { path, points, dot: w.spark(color, 0.052) };
    });
    return {
      metric: `${itm}/${numPaths} ITM · mean payoff ${(total / numPaths).toFixed(2)}`,
      formula: 'Δlog S = (μ − σ²/2)Δt + σ√Δt Z',
      animate(t) {
        const frame = Math.min(steps, t * steps * 1.15);
        tick = Math.floor(frame);
        paths.forEach(({ path, points, dot }) => {
          path.geometry.setDrawRange(0, tick + 1);
          dot.position.lerpVectors(points[tick], points[Math.min(steps, tick + 1)], frame - tick);
        });
      },
    };
  },
};
