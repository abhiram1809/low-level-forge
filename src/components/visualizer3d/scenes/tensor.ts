import type { Mesh, QuadraticBezierCurve3 } from 'three';
import type { Params, Point, SceneDefinition } from '../types';
import { amber, cyan, ice, mint, violet } from '../world';

function layout({ layoutMode: mode, rows: r = 4, cols: c = 6 }: Params) {
  if (mode === 1) return { shape: [c, r, 3], stride: [1, c, r * c] };
  if (mode === 2) return { shape: [3, r, Math.ceil(c / 2)], stride: [r * c, c, 2] };
  return { shape: [3, r, c], stride: [r * c, c, 1] };
}
export const tensor: SceneDefinition = {
  type: 'tensor-strides-3d', label: 'Tensor views & strides',
  description: 'Trace logical coordinates to physical storage without copying data.',
  defaultParams: { layoutMode: 0, highlightIndex: 7 },
  annotations: [
    { label: 'Logical view', detail: 'A 3D .T reverses all axes. A slice here selects x[:, :, ::2].', color: cyan },
    { label: 'Address', detail: 'Storage offset = d × s₀ + r × s₁ + c × s₂.', color: mint },
    { label: 'Neighbor', detail: 'Moving one column changes the address by s₂ elements.', color: amber },
  ],
  controls: [
    { key: 'layoutMode', label: 'View', min: 0, max: 2, format: v => ['Contiguous', '.T', '::2'][v] },
    { key: 'highlightIndex', label: 'Logical index', min: 0, max: p => layout(p).shape.reduce((a, b) => a * b) - 1 },
  ],
  advance: 'highlightIndex', seconds: 1.8, view: [5, 6, 16],
  build(w, p) {
    const { shape, stride } = layout(p), [d, r, c] = shape;
    const count = (p.rows ?? 4) * (p.cols ?? 6) * 3, index = p.highlightIndex;
    const neighbor = index % c === c - 1 ? index - 1 : index + 1;
    const step = 14 / count;
    const storage = (address: number): Point => [(address - (count - 1) / 2) * step, 0, 3.4];
    const cells = [], connections: { curve: QuadraticBezierCurve3; bead: Mesh }[] = [], addresses: number[] = [];
    for (let i = 0; i < d * r * c; i++) {
      const coord = [Math.floor(i / (r * c)), Math.floor(i / c) % r, i % c];
      const address = coord.reduce((sum, v, j) => sum + v * stride[j], 0);
      addresses.push(address);
      const at: Point = [(coord[2] - (c - 1) / 2) * 1.05, 2 + coord[0] * 0.76, (coord[1] - (r - 1) / 2) * 0.94 - 1];
      const chosen = i === index || i === neighbor;
      const color = i === index ? mint : i === neighbor ? amber : coord[0] % 2 ? '#55429b' : '#11677d';
      cells.push({
        at, size: [0.84, 0.52, 0.72] as Point, color,
        info: `view[${coord.join(', ')}]\n${coord.map((n, j) => n + '×' + stride[j]).join(' + ')} = ${address}\nFP32 byte +${address * 4}`
      });
      if (chosen || Math.floor(i / c) === Math.floor(index / c)) {
        const curve = w.arc(at, storage(address), 0.45, chosen ? color : violet, chosen ? 0.035 : 0);
        if (chosen) connections.push({ curve, bead: w.spark(ice, 0.11) });
      }
    }
    const a = addresses[index], b = addresses[neighbor];
    for (let i = 0; i < count; i++) {
      const logical = addresses.indexOf(i);
      cells.push({
        at: storage(i), size: [step * 0.88, 0.34, 1.17] as Point,
        color: i === a ? mint : i === b ? amber : logical === -1 ? '#222f41' : '#196584',
        info: `storage[${i}] · byte +${i * 4}\n${logical === -1 ? 'Skipped by slice' : 'Logical index ' + logical}`
      });
    }
    w.cells(cells);
    w.cage([0, 0, 3.4], [14.05, 0.39, 1.27], cyan);
    w.label([0, 2 + d * 0.76, -1], `VIEW  (${shape.join(', ')})`);
    w.label([0, -0.54, 4.2], `STORAGE · ${count} × FP32`);
    w.label([storage(a)[0], 0.67, 3.5], `[${a}]`, '#6ee7b7');
    return {
      metric: `stride = (${stride.join(', ')})`,
      formula: `offset ${a}  ·  ${neighbor > index ? '+' : '−'}1 col → ${b - a > 0 ? '+' : ''}${b - a} elements`,
      animate(t) {
        connections.forEach(({ curve, bead }) => curve.getPoint(t, bead.position));
      },
    };
  },
};
