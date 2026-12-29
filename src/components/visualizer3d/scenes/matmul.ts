import * as T from 'three';
import type { Point, SceneDefinition } from '../types';
import { amber, clamp, cyan, mint, smooth, violet } from '../world';

export const matmul: SceneDefinition = {
  type: 'tiled-matmul-3d', label: 'Tiled matrix multiply',
  description: 'Follow one C tile through shared-memory staging and K-axis accumulation.',
  defaultParams: { matrixDim: 16, tileSize: 4, phaseK: 0 },
  annotations: [
    { label: 'A · rows', detail: 'Load the output tile’s rows at the current K interval.', color: cyan },
    { label: 'B · columns', detail: 'Stage matching K rows and output columns in shared memory.', color: violet },
    { label: 'C += As × Bs', detail: 'Brightness tracks completed inner products for the active tile.', color: mint },
  ],
  controls: [
    { key: 'matrixDim', label: 'Matrix N', min: 4, max: 64 },
    { key: 'tileSize', label: 'Tile edge', min: 1, max: p => Math.min(p.matrixDim, 16) },
    { key: 'phaseK', label: 'K phase', min: 0, max: p => Math.ceil(p.matrixDim / p.tileSize) - 1 },
  ],
  seconds: 3, advance: 'phaseK', view: [5, 11, 13],
  build(w, { matrixDim: n, tileSize: b, phaseK: k }) {
    const start = k * b, end = Math.min(n, start + b), inner = end - start;
    const pitch = 4.7 / n;
    const center = (i: number, count = 1) => pitch * (i + count / 2 - n / 2);
    const offset = Math.floor((n - b) / (2 * b)) * b;
    const tile = center(offset, b), axis = center(start, inner);
    const output: Point = [2.95 + tile, 0.32, 2.95 + tile];
    const matrices: [string, number, number, string][] = [
      ['A', -2.95, 2.95, cyan], ['B', 2.95, -2.95, violet], ['C', 2.95, 2.95, mint],
    ];
    const cells = [], active = [];
    for (const [name, x, z, color] of matrices) {
      w.cage([x, 0, z], [4.76, 0.24, 4.76], color);
      w.label([x, 0.35, z + 2.76], name + ' · ' + n + '×' + n);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const row = name === 'B' ? start : offset, col = name === 'A' ? start : offset;
        const on = i >= row && i < row + b && j >= col && j < col + b;
        const cell = {
          at: [x + center(j), 0, z + center(i)] as Point,
          size: [0.89 * pitch, 0.18, 0.89 * pitch] as Point,
          color: new T.Color(color).multiplyScalar(on ? 1.42 : name === 'C' ? 0.065 : 0.22),
          info: `${name}[${i}, ${j}]  ·  ${on ? 'active tile' : 'outside tile'}\n${name === 'C' ? 'Output element' : 'FP32 source'}  ·  byte +${(i * n + j) * 4}`
        };
        if (name === 'C' && on) active.push(cell);
        else cells.push(cell);
      }
    }
    w.cells(cells);
    const result = w.cells(active);
    w.cage(output, [b * pitch, 0.46, b * pitch], mint);
    const staging = [
      {
        name: 'As', origin: [-2.95 + axis, 0.26, 2.95 + tile] as Point, target: [-2.95, 2.5, 1.1] as Point,
        color: cyan, width: inner * pitch, depth: b * pitch
      },
      {
        name: 'Bs', origin: [2.95 + tile, 0.26, -2.95 + axis] as Point, target: [2.95, 2.5, -2.95] as Point,
        color: violet, width: b * pitch, depth: inner * pitch
      },
    ].map(({ name, origin, target, color, width, depth }) => {
      w.cage(origin, [width, 0.33, depth], color);
      w.cage(target, [width, 0.42, depth], color);
      w.label([target[0], 3.12, target[2]], name + ' · SRAM', name === 'As' ? '#67e8f9' : '#c4b5fd');
      const load = w.arc(origin, target, 0.25, color);
      const packet = w.box(origin, [width, 0.32, depth], color, `${name} · ${b * inner} values\nK ∈ [${start}, ${end})`, 0.84);
      const mac = w.arc(target, output, 0.64, amber, 0.026);
      return { load, packet, mac, sparks: Array.from({ length: 4 }, () => w.spark(amber, 0.095)) };
    });
    const fill = new T.Color();
    return {
      metric: `K ${start}–${end - 1} · ${(b * b * inner).toLocaleString()} FMAs`,
      formula: `C += As × Bs  ·  ${(b / 4).toFixed(2)} FLOP/B of FP32 input`,
      animate(t) {
        for (const { load, packet, mac, sparks } of staging) {
          load.getPoint(smooth(t / 0.4), packet.position);
          sparks.forEach((spark, i) => {
            const f = (t - 0.4) * 2.9 - i * 0.21;
            spark.visible = f >= 0 && f <= 1;
            mac.getPoint(clamp(f), spark.position);
          });
        }
        const fraction = (start + inner * smooth((t - 0.68) / 0.3)) / n;
        fill.set(mint).multiplyScalar(0.22 + fraction * 1.75);
        for (let i = 0; i < active.length; i++) result.setColorAt(i, fill);
        result.instanceColor!.needsUpdate = true;
      },
    };
  },
};
