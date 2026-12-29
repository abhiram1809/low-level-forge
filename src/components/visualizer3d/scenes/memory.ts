import type { Point, SceneDefinition } from '../types';
import { amber, cyan, mint, rose, violet } from '../world';

export const memory: SceneDefinition = {
  type: 'memory-hierarchy-3d', label: 'GPU memory hierarchy',
  description: 'Explore warp memory transactions, SRAM banks and the cost of contention.',
  defaultParams: { stride: 1, coalesced: 1, activeThreads: 32 },
  annotations: [
    { label: 'Unique bank', detail: 'Bank = FP32 word index mod 32. Try stride 33 for padding.', color: mint },
    { label: 'Conflict', detail: 'Distinct words in one bank serialize. A broadcast is different.', color: rose },
    { label: 'HBM sector', detail: 'Eight aligned FP32 words occupy one 32-byte sector.', color: cyan },
  ],
  controls: [
    { key: 'stride', label: 'Bank stride', min: 1, max: 33 },
    { key: 'coalesced', label: 'Global load', min: 0, max: 1, format: n => n ? 'Coalesced' : 'Strided' },
    { key: 'activeThreads', label: 'Active lanes', min: 1, max: 32 },
  ],
  seconds: 2.5, view: [3, 5, 16],
  build(w, { stride, coalesced, activeThreads }) {
    const lanes = Array.from({ length: activeThreads }, (_, i) => i);
    const bank = (i: number) => (i * stride) % 32;
    const banks = Array.from({ length: 32 }, (_, n) => lanes.filter(i => bank(i) === n));
    const degree = Math.max(...banks.map(list => list.length));
    const word = (i: number) => i * (coalesced ? 1 : 8);
    const sectors = new Set(lanes.map(i => Math.floor(word(i) / 8))).size;
    const x = (i: number) => (i - 15.5) * 0.39;
    const tiers: [string, number, number, number, string][] = [
      ['REGISTERS', 6.6, 6, 1.35, violet], ['SHARED · 32 BANKS', 4.7, 12.65, 1.65, mint],
      ['L1 / L2', 2.6, 13.25, 2.3, amber], ['HBM · FP32', 0.35, 14, 3, cyan],
    ];
    for (const [name, y, width, depth, color] of tiers) {
      w.box([0, y, 0], [width, 0.23, depth], color, name, 0.17);
      w.cage([0, y, 0], [width, 0.24, depth], color);
      w.label([-width / 2 + 1.1, y + 0.6, -depth / 2], name, '#cbd5e1');
    }
    const cells = [];
    for (let i = 0; i < 32; i++) {
      const users = banks[i];
      const color = users.length > 1 ? rose : users.length ? mint : '#24364a';
      cells.push({
        at: [x(i), 5.06, 0] as Point, size: [0.32, 0.45, 1.32] as Point, color,
        info: `Bank ${i}  ·  ${users.length} request(s)\nLanes  ${users.join(', ') || 'idle'}\nWords  ${users.map(l => l * stride).join(', ') || '—'}`
      });
      cells.push({
        at: [(i - 15.5) * 0.18, 6.91, 0] as Point, size: [0.13, 0.31, 1.06] as Point,
        color: i < activeThreads ? violet : '#293147', info: `Lane ${i} · private registers`
      });
      if (i < activeThreads) {
        const sector = Math.floor(word(i) / 8);
        cells.push({
          at: [x(i), 0.65, 0] as Point, size: [0.33, 0.29, 2.4] as Point,
          color: coalesced && sector % 2 ? '#327db9' : cyan,
          info: `Lane ${i}  ·  HBM word ${word(i)}\nByte +${4 * word(i)}  ·  sector ${sector}\nShared word ${i * stride} → bank ${bank(i)}`
        });
      }
    }
    w.cells(cells);
    for (let i = 0; i < activeThreads; i += coalesced ? 8 : 1) {
      const n = Math.min(coalesced ? 8 : 1, activeThreads - i);
      w.cage([x(i + (n - 1) / 2), 0.65, 0], [0.39 * n - 0.02, 0.36, 2.55], cyan);
    }
    const packets = lanes.map(i => {
      const n = bank(i), conflict = banks[n].length > 1;
      const color = conflict ? rose : mint;
      const a: Point = [x(i), 0.83, 0.9], b: Point = [x(n), 5.1, 0.68];
      const curve = w.arc(a, b, 0.26, color, 0, `Lane ${i} → bank ${n}\n${banks[n].length} word(s) in bank`);
      return { curve, bead: w.spark(color, 0.081), slot: banks[n].indexOf(i), total: banks[n].length };
    });
    return {
      metric: `${degree > 1 ? degree + '-way conflict' : 'Conflict-free'} · ${sectors} HBM sector${sectors === 1 ? '' : 's'}`,
      formula: `bank = (lane × ${stride}) % 32  ·  HBM stride ${word(1)}`,
      animate(t) {
        packets.forEach(({ curve, bead, slot, total }) => {
          const progress = t * 1.42 - 0.4 * slot / total;
          bead.visible = progress >= 0 && progress <= 1;
          curve.getPoint(Math.max(0, Math.min(1, progress)), bead.position);
        });
      },
    };
  },
};
