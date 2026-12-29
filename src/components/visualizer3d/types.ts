import type { Scene3DAnnotation, Scene3DSpec, Scene3DType } from '../../../shared/types';
import type { World } from './world';

export interface Scene3DViewportProps {
  spec: Scene3DSpec;
  className?: string;
  compact?: boolean;
}

export interface CatalogEntry {
  type: Scene3DType;
  label: string;
  description: string;
  defaultParams: Record<string, number>;
  annotations: Scene3DAnnotation[];
}

export type Params = Record<string, number>;
export type Point = [number, number, number];
export interface Parameter {
  key: string;
  label: string;
  min: number;
  max: number | ((p: Params) => number);
  step?: number;
  format?: (value: number) => string;
}
export interface SceneController {
  metric: string;
  formula: string;
  animate: (progress: number) => void;
}

export interface SceneDefinition extends CatalogEntry {
  /** Declare dependent sliders after their inputs. */
  controls: Parameter[];
  /** Optional discrete state to increment after each animation cycle. */
  advance?: string;
  seconds: number;
  view: Point;
  build: (world: World, params: Params) => SceneController;
}

export const maximum = (control: Parameter, p: Params) =>
  typeof control.max === 'number' ? control.max : control.max(p);

export function normalize(scene: SceneDefinition, values: Params): Params {
  const p = { ...scene.defaultParams, ...values };
  for (const control of scene.controls) {
    const { key, min, step = 1 } = control;
    const raw = Number.isFinite(values[key]) ? values[key] : scene.defaultParams[key];
    const snapped = min + Math.round((raw - min) / step) * step;
    p[key] = Math.min(maximum(control, p), Math.max(min, +snapped.toFixed(6)));
  }
  return p;
}
