import type { Params, Point, SceneDefinition } from '../types';
import { amber, cyan, ice, mint, rose, vec, violet } from '../world';

const warps = (p: Params) => Math.ceil(p.blockX * p.blockY * (p.layers ?? 2) / 32);

export const threadGrid: SceneDefinition = {
  type: 'thread-grid-3d', label: 'CUDA thread grid',
  description: 'Trace a lane from its block coordinates to a global linear index.',
  defaultParams: { gridX: 3, gridY: 2, blockX: 8, blockY: 4, activeWarp: 0 },
  annotations: [
    { label: 'Block', detail: 'Each cage contains blockDim.x × blockDim.y × 2 threads.', color: cyan },
    { label: 'Warp', detail: 'Groups of 32 consecutive local IDs restart at each block.', color: mint },
    { label: 'Lane 0', detail: 'X varies fastest, then Y, then Z.', color: amber },
  ],
  controls: [
    { key: 'gridX', label: 'Grid X', min: 1, max: 5 }, { key: 'gridY', label: 'Grid Y', min: 1, max: 4 },
    { key: 'blockX', label: 'Block X', min: 1, max: 32 }, { key: 'blockY', label: 'Block Y', min: 1, max: 8 },
    { key: 'activeWarp', label: 'Warp in grid', min: 0, max: p => warps(p) * p.gridX * p.gridY - 1 },
  ],
  seconds: 1.65, advance: 'activeWarp', view: [5, 8, 12],
  build(w, p) {
    const { gridX, gridY, blockX, blockY, activeWarp } = p;
    const layers = p.layers ?? 2;
    const count = blockX * blockY * layers;
    const perBlock = warps(p), active = Math.floor(activeWarp / perBlock), warp = activeWarp % perBlock;
    const step = Math.min(0.78, 16 / (gridX * (blockX + 2)), 11 / (gridY * (blockY + 2)));
    const cells = [], lanes: Point[] = [];
    for (let block = 0; block < gridX * gridY; block++) {
      const bx = block % gridX, by = Math.floor(block / gridX);
      const x = (bx - (gridX - 1) / 2) * (blockX + 2) * step;
      const z = (by - (gridY - 1) / 2) * (blockY + 2) * step;
      const selected = block === active;
      const size: Point = [(blockX + 0.6) * step, (layers * 1.64 + 0.07) * step, (blockY + 0.6) * step];
      w.cage([x, (layers === 1 ? 1.18 : 2) * step, z], size, selected ? mint : cyan, selected ? 1 : 0.62);
      w.anchors.push(vec([x, 4.55 * step, z]));
      if (selected) {
        w.box([x, (layers === 1 ? 1.18 : 2) * step, z], size, mint, undefined, 0.055);
        w.label([x, 4.55 * step, z], `B(${bx},${by},0) · W${warp}`, '#6ee7b7');
      }
      for (let i = 0; i < count; i++) {
        const tx = i % blockX, ty = Math.floor(i / blockX) % blockY, tz = Math.floor(i / (blockX * blockY));
        const gx = bx * blockX + tx, gy = by * blockY + ty;
        const gid = gx + gridX * blockX * (gy + gridY * blockY * tz);
        const masked = p.arrayLength != null && gid >= p.arrayLength;
        const localWarp = Math.floor(i / 32);
        const on = selected && localWarp === warp;
        const at: Point = [
          x + (tx - (blockX - 1) / 2) * step,
          step * (1.18 + tz * 1.64),
          z + (ty - (blockY - 1) / 2) * step,
        ];
        if (on) lanes.push(at);
        const side = step * (on ? 0.79 : 0.56);
        cells.push({
          at, size: [side, side, side] as Point,
          color: masked ? rose : on ? (i % 32 ? mint : amber) : (localWarp % 2 ? '#564592' : '#13728b'),
          info: `Global ID ${gid}${masked ? " · masked" : ""}  ·  (${gx}, ${gy}, ${tz})\nblockIdx = (${bx}, ${by}, 0)\nthreadIdx = (${tx}, ${ty}, ${tz})\nWarp ${localWarp}  ·  lane ${i % 32}`
        });
      }
    }
    w.cells(cells);
    const pulse = w.spark(ice, 0.36 * step);
    w.line(lanes.map(([x, y, z]) => pulse.position.clone().set(x, y + step * 0.5, z)), violet);
    return {
      metric: `${(count * gridX * gridY).toLocaleString()} threads · ${lanes.length}/32 lanes`,
      formula: `blockDim = (${blockX}, ${blockY}, ${layers})  ·  ${perBlock} warp${perBlock === 1 ? '' : 's'}/block`,
      animate(t) {
        const [x, y, z] = lanes[Math.min(lanes.length - 1, Math.floor(t * lanes.length))];
        pulse.position.set(x, y + step * 0.5, z);
      },
    };
  },
};
