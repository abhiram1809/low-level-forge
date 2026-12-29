import * as T from 'three';
import type { Point, SceneDefinition } from '../types';
import { amber, cyan, ice, mint, rose, smooth, violet } from '../world';

export const orderbook: SceneDefinition = {
  type: 'orderbook-depth-3d', label: 'Order book & event ring',
  description: 'Inspect cumulative bid and ask depth above a cache-aligned event queue.',
  defaultParams: { spreadBps: 4, imbalance: 0.2, sweepIntensity: 0.55 },
  annotations: [
    { label: 'Bids', detail: 'Cumulative resting buy volume grows away from the mid price.', color: mint },
    { label: 'Asks', detail: 'An aggressive buy consumes the nearest offers first.', color: rose },
    { label: 'SPSC ring', detail: 'Head is the next write and tail is the next read. Each slot spans 64 B.', color: cyan },
  ],
  controls: [
    { key: 'spreadBps', label: 'Spread (bp)', min: 1, max: 20 },
    { key: 'imbalance', label: 'Imbalance', min: -0.9, max: 0.9, step: 0.05, format: v => (v * 100).toFixed(0) + '%' },
    { key: 'sweepIntensity', label: 'Buy sweep', min: 0, max: 1, step: 0.05, format: v => (v * 100).toFixed(0) + '%' },
  ],
  view: [5, 9, 19], seconds: 5,
  build(w, { spreadBps, imbalance, sweepIntensity, levels = 9, depthScale = 1 }) {
    const gap = 0.34 + spreadBps * 0.12, width = 5.4 / levels;
    const base = 2.95, history = 8, scale = 0.014 / depthScale;
    const cells = [], asks: { bar: T.Mesh; h: number }[] = [];
    for (const side of [-1, 1]) {
      const bid = side < 0, color = bid ? mint : rose;
      const name = bid ? 'BID' : 'ASK';
      for (let time = 0; time < history; time++) {
        let volume = 0;
        const now = time === history - 1;
        for (let i = 0; i < levels; i++) {
          const price = 100 + side * (spreadBps / 2 + i) * 0.01;
          volume += depthScale * (1 - side * imbalance) * (12 + 4 * Math.cos(i * 1.7 + time * 0.75));
          const h = volume * scale;
          const x = side * (gap / 2 + (i + 0.5) * width), z = (time - history + 1) * 0.63 - 0.6;
          const at: Point = [x, base + h / 2, z], size: Point = [width * 0.93, h, 0.56];
          const info = `${name}  $${price.toFixed(3)}  ·  t−${history - time - 1}\nCumulative depth ${volume.toFixed(1)}`;
          if (now && !bid) {
            const bar = w.box(at, size, color, () => info + '\nRemaining ' + (bar.scale.y / scale).toFixed(1));
            asks.push({ bar, h });
          } else cells.push({ at, size, color: new T.Color(color).multiplyScalar(now ? 1 : 0.27 + time * 0.066), info });
        }
      }
      w.label([side * (gap / 2 + 3.6), base + 2.75, -3], name + ' DEPTH', bid ? '#6ee7b7' : '#fda4af');
    }
    w.cells(cells);
    w.cage([0, base - 0.07, -2.8], [gap + 10.85, 0.12, 5.17], cyan, 0.45);
    w.label([0, base + 0.5, -0.38], spreadBps + ' bp');
    w.label([-6.3, base, -4.95], 'TIME ↘');
    const spread = w.box([0, base + 0.07, -2.78], [gap, 0.055, 4.95], amber, 'Bid–ask spread', 0.6);
    const sweep = w.spark(amber, 0.14);
    const ring = (slot: number, y: number): Point => {
      const angle = slot * Math.PI / 8;
      return [3.55 * Math.sin(angle), y, 2.05 + 2.32 * Math.cos(angle)];
    };
    let last = -1;
    const slots = Array.from({ length: 16 }, (_, i) => ({
      at: ring(i, 0.1), size: [0.75, 0.37, 0.66] as Point, color: '#344765',
      info: () => {
        const distance = (i - last + 16) % 16;
        const role = distance === 0 ? 'Consumer tail · next read' : distance === 5
          ? 'Producer head · next write' : distance < 5 ? 'Queued event' : 'Free slot';
        return `Slot ${i}  ·  64 B aligned\n${role}\nByte offset ${i * 64}  ·  index = seq & 15`;
      },
    }));
    const queue = w.cells(slots);
    w.line(Array.from({ length: 65 }, (_, i) => new T.Vector3(...ring(i / 4, 0.12))), cyan);
    w.label([-5.4, 0.15, 2.05], '16 × 64 B');
    const cursors = [{ offset: 5, label: 'HEAD', color: cyan }, { offset: 0, label: 'TAIL', color: violet }]
      .map(({ offset, label, color }) => ({ offset, orb: w.spark(color, 0.16), tag: w.label(ring(offset, 0.9), label, ice) }));
    const colors = [new T.Color('#31415a'), new T.Color('#236c8c'), new T.Color(cyan), new T.Color(violet)];
    return {
      metric: `${spreadBps} bp spread · ${(100 * imbalance).toFixed(0)}% imbalance`,
      formula: '(bid − ask) / (bid + ask)  ·  5/16 queued',
      animate(t) {
        const f = smooth((t - 0.15) / 0.52) * (1 - smooth((t - 0.78) / 0.2));
        const consumed = asks[levels - 1].h * sweepIntensity * f;
        asks.forEach(({ bar, h }) => {
          bar.scale.y = Math.max(0.001, h - consumed);
          bar.position.y = base + bar.scale.y / 2;
        });
        sweep.visible = sweepIntensity > 0;
        sweep.position.set(gap / 2 + 5.4 * sweepIntensity * f, base + 0.15, -0.6);
        spread.scale.z = 4.72 + 0.24 * Math.sin(t * 4 * Math.PI);
        const tail = Math.floor(t * 16);
        if (last === tail) return;
        last = tail;
        for (let i = 0; i < 16; i++) {
          const d = (i - tail + 16) % 16;
          queue.setColorAt(i, colors[d === 0 ? 3 : d === 5 ? 2 : d < 5 ? 1 : 0]);
        }
        queue.instanceColor!.needsUpdate = true;
        cursors.forEach(({ offset, orb, tag }) => {
          orb.position.set(...ring(tail + offset, 0.51));
          tag.position.set(...ring(tail + offset, 1.15));
        });
      },
    };
  },
};
