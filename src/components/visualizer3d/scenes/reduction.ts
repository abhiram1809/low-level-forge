import type { Point, SceneDefinition } from '../types';
import { amber, cyan, ice, mint, slate, vec, violet } from '../world';

export const reduction: SceneDefinition = {
  type: 'warp-reduction-3d', label: 'Warp shuffle & scan',
  description: 'See which lanes exchange values at each depth of a warp reduction.',
  defaultParams: { step: 1, mode: 0 },
  annotations: [
    { label: 'Tree', detail: 'Only the lower half of the remaining lanes keep a sum at each step.', color: mint },
    { label: 'XOR', detail: 'Both partners keep the sum. All lanes finish with 528.', color: cyan },
    { label: 'Inclusive scan', detail: 'The front row adds a predecessor at doubling distances.', color: amber },
  ],
  controls: [
    { key: 'step', label: 'Step', min: 0, max: 5 },
    { key: 'mode', label: 'Shuffle', min: 0, max: 1, format: v => v ? 'XOR + scan' : 'Tree reduce' },
  ],
  seconds: 2.35, advance: 'step', view: [3, 6, 16],
  build(w, { step, mode }) {
    const values = Array.from({ length: 32 }, (_, i) => i + 1);
    const offset = step ? 32 >> step : 32, scanOffset = 2 ** (step - 1);
    const x = (i: number) => (i - 15.5) * 0.48;
    function row(scan: boolean) {
      const z = scan ? 3.3 : mode ? -2.7 : 0;
      w.anchors.push(vec([-7.5, 4.75, z]));
      let sums = values, previous = values;
      for (let s = 1; s <= step; s++) {
        previous = sums;
        const d = 32 >> s, distance = 2 ** (s - 1);
        sums = previous.map((v, i) => scan ? v + (previous[i - distance] ?? 0) :
          mode ? v + previous[i ^ d] : i < d ? v + previous[i + d] : 0);
      }
      const color = scan ? amber : mode ? cyan : mint;
      const cells = values.map((_, i) => {
        const height = sums[i] ? 0.32 + Math.sqrt(sums[i] / 528) * 1.36 : 0.11;
        const partner = scan ? i - scanOffset : mode ? i ^ offset : i + offset;
        const expression = step && sums[i] && partner >= 0 ?
          `${previous[i]} + ${previous[partner]} = ${sums[i]}` : sums[i] || 'inactive';
        return {
          at: [x(i), height / 2, z] as Point, size: [0.39, height, 0.88] as Point,
          color: sums[i] ? color : previous[i] ? violet : '#273349',
          info: `${scan ? 'Scan' : mode ? 'XOR' : 'Tree'} · lane ${i}\n${expression}`
        };
      });
      w.cells(cells);
      w.cage([0, 0, z], [15.5, 0.1, 1], slate);
      for (const i of [0, 8, 16, 24, 31]) w.label([x(i), -0.18, z + 0.78], String(i));
      w.label([0, -0.84, z + 0.96], scan ? 'SCAN  ·  +' + sums[31] : (mode ? 'XOR' : 'TREE') + '  ·  L0 = ' + sums[0], scan ? '#fcd34d' : ice);
      if (!step) return [];
      const count = scan ? 32 - scanOffset : mode ? 16 : offset;
      const dests = mode && !scan ? values.map((_, i) => i).filter(i => (i & offset) === 0) :
        Array.from({ length: count }, (_, i) => scan ? i + scanOffset : i);
      return dests.map(i => {
        const j = scan ? i - scanOffset : i + offset;
        const lift = 0.65 + Math.abs(j - i) * 0.17 + 0.16 * (i % 3);
        const curve = w.arc([x(j), cells[j].size[1], z], [x(i), cells[i].size[1], z], lift, color, 0.022,
          `Lane ${j} ${mode && !scan ? '↔' : '→'} ${i}\nTransfer ${previous[j]}`);
        return { curve, bead: w.spark(ice), back: mode && !scan ? w.spark(violet) : undefined };
      });
    }
    const arcs = [...row(false), ...(mode ? row(true) : [])];
    return {
      metric: `${mode ? 32 : offset}/32 active · step ${step}/5`,
      formula: !step ? 'Input = lane + 1' : mode ? `XOR ${offset}  ·  scan ↑ ${scanOffset}` : `shfl_down(value, ${offset})  ·  lane < ${offset}`,
      animate(t) {
        for (const { curve, bead, back } of arcs) {
          curve.getPoint(t, bead.position);
          if (back) curve.getPoint(1 - t, back.position);
        }
      },
    };
  },
};
