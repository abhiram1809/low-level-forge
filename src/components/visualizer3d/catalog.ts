import type { Scene3DSpec } from '../../../shared/types';
import { threadGrid } from './scenes/threadGrid';
import { memory } from './scenes/memory';
import { matmul } from './scenes/matmul';
import { reduction } from './scenes/reduction';
import { triton } from './scenes/triton';
import { tensor } from './scenes/tensor';
import { orderbook } from './scenes/orderbook';
import { monteCarlo } from './scenes/monteCarlo';
import { normalize, type CatalogEntry, type Params, type SceneDefinition } from './types';

export const definitions: SceneDefinition[] = [
  threadGrid, memory, matmul, reduction, triton, tensor, orderbook, monteCarlo,
];

export const SCENE_3D_CATALOG: CatalogEntry[] = definitions.map(
  ({ type, label, description, defaultParams, annotations }) => ({ type, label, description, defaultParams, annotations }),
);

// Some problem specs describe the kernel launch instead of the lab controls.
export function initialParams(scene: SceneDefinition, spec: Scene3DSpec) {
  const raw = spec.defaultParams;
  const p: Params = {};
  const bounded = (value: number, min: number, max: number, fallback: number) =>
    Number.isFinite(value) ? Math.max(min, Math.min(max, Math.round(value))) : fallback;
  switch (spec.type) {
    case 'thread-grid-3d':
      if (raw.blocks && raw.threadsPerBlock) {
        p.gridX = raw.blocks;
        p.gridY = 1;
        p.blockX = raw.threadsPerBlock;
        p.blockY = 1;
        p.layers = 1;
        p.arrayLength = raw.arrayLength;
      }
      break;
    case 'memory-hierarchy-3d':
      p.stride = raw.tileSize + (raw.padding ?? 0);
      break;
    case 'tiled-matmul-3d':
      p.matrixDim = raw.n;
      p.phaseK = raw.activeTileK;
      break;
    case 'warp-reduction-3d':
      p.step = raw.activeStep;
      break;
    case 'triton-blocks-3d':
      if (raw.numPrograms) {
        p.numElements = (raw.numPrograms - 1) * raw.blockSize + (raw.tailValid ?? raw.blockSize);
        p.activePid = raw.numPrograms - 1;
      }
      break;
    case 'tensor-strides-3d':
      p.layoutMode = raw.transposed;
      p.highlightIndex = raw.offset;
      p.rows = bounded(raw.rows, 2, 8, 4);
      p.cols = bounded(raw.cols, 3, 8, 6);
      break;
    case 'orderbook-depth-3d':
      p.spreadBps = raw.spread;
      p.levels = bounded(raw.levels, 2, 12, 9);
      p.depthScale = raw.depthScale > 0 && raw.depthScale <= 10 ? raw.depthScale : 1;
      break;
    case 'monte-carlo-paths-3d':
      p.steps = bounded(raw.steps, 8, 96, 48);
      break;
  }
  for (const { key } of scene.controls) if (key in raw) p[key] = raw[key];
  return normalize(scene, p);
}
