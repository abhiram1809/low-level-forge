import type { Point, SceneDefinition } from '../types';
import { amber, cyan, ice, mint, smooth, violet } from '../world';

export const triton: SceneDefinition = {
  type: 'triton-blocks-3d', label: 'Triton program IDs',
  description: 'Map a tiled launch onto a tensor and follow a fused softmax through SRAM.',
  defaultParams: { numElements: 58, blockSize: 16, activePid: 3 },
  annotations: [
    { label: 'Valid offset', detail: 'pid × BLOCK_SIZE + lane < N enables a load and store.', color: cyan },
    { label: 'Masked tail', detail: 'Skip out-of-range addresses. Use −∞ for a softmax maximum.', color: amber },
    { label: 'Fused SRAM', detail: 'Keep max, exponentials and normalization on chip.', color: violet },
  ],
  controls: [
    { key: 'numElements', label: 'Elements N', min: 1, max: 256 },
    { key: 'blockSize', label: 'Block size', min: 4, max: 64, step: 4 },
    { key: 'activePid', label: 'Program ID', min: 0, max: p => Math.ceil(p.numElements / p.blockSize) - 1 },
  ],
  advance: 'activePid', seconds: 3.2, view: [4, 8, 15],
  build(w, { numElements: n, blockSize: b, activePid: pid }) {
    const programs = Math.ceil(n / b), tail = programs * b - n;
    const across = Math.min(programs, 4), rows = Math.ceil(programs / across);
    const cols = Math.min(b, 8), depth = Math.ceil(b / cols);
    const dx = Math.min(4.2, 14 / across), dz = Math.min(3.4, 8 / rows);
    const cells = [];
    const origin = (id: number): Point => [((id % across) - (across - 1) / 2) * dx, 0.26,
    (Math.floor(id / across) - (rows - 1) / 2) * dz + 1];
    for (let id = 0; id < programs; id++) {
      const [x, y, z] = origin(id);
      w.cage([x, y, z], [dx * 0.94, 0.46, dz * 0.9], id === pid ? mint : cyan, id === pid ? 1 : 0.4);
      if (id === pid || programs <= 4) w.label([x, 0.35, z + dz * 0.54], `pid ${id}`, id === pid ? '#6ee7b7' : ice);
      for (let lane = 0; lane < b; lane++) {
        const index = id * b + lane, valid = index < n;
        cells.push({
          at: [x + ((lane % cols + 0.5) / cols - 0.5) * dx * 0.88, y,
          z + ((Math.floor(lane / cols) + 0.5) / depth - 0.5) * dz * 0.8] as Point,
          size: [dx * 0.74 / cols, 0.34, dz * 0.68 / depth] as Point,
          color: valid ? (id === pid ? cyan : '#14556e') : amber,
          info: `tl.program_id(0) = ${id}\n${id} × ${b} + ${lane} = ${index}\n${index} < ${n} → ${valid ? 'load / store' : 'masked'}`
        });
      }
    }
    w.cells(cells);
    const load: Point = [-4.4, 3.3, -1], fuse: Point = [0, 3.3, -1], store: Point = [4.4, 3.3, -1];
    const stages: [Point, string, string, string][] = [
      [load, 'LOAD', cyan, 'tl.load(x + offsets, mask, other=−∞)'],
      [fuse, 'SRAM · FUSE', violet, 'm = max(x)\np = exp(x − m)\ny = p / sum(p)'],
      [store, 'STORE', mint, 'tl.store(y + offsets, y, mask)'],
    ];
    stages.forEach(([at, name, color, info]) => {
      w.box(at, [3, 0.65, 1.4], color, info, 0.37);
      w.cage(at, [3, 0.65, 1.4], color);
      w.label([at[0], 4.08, at[2]], name);
    });
    const nodes = [origin(pid), load, fuse, store, origin(pid)];
    const links = nodes.slice(1).map((to, i) => w.arc(nodes[i], to, 0.44, i < 2 ? cyan : mint, 0.024));
    const packet = w.spark(ice, 0.16);
    return {
      metric: `${programs} program${programs === 1 ? '' : 's'} · ${tail} masked lane${tail === 1 ? '' : 's'}`,
      formula: `pid ${pid}  ·  [${pid * b}, ${Math.min(n, (pid + 1) * b)})  ·  0 HBM spills`,
      animate(t) {
        const stage = Math.min(3, Math.floor(t * 4));
        links[stage].getPoint(smooth(t * 4 - stage), packet.position);
      },
    };
  },
};
