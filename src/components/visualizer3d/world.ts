import * as T from 'three';
import type { Point } from './types';

export const cyan = '#06b6d4', mint = '#10b981', violet = '#8b5cf6',
  amber = '#f59e0b', rose = '#f43f5e', slate = '#435775', ice = '#a5f3fc';
export const vec = (point: Point) => new T.Vector3(...point);
export const clamp = (x: number) => Math.min(1, Math.max(0, x));
export const smooth = (x: number) => clamp(x) ** 2 * (3 - 2 * clamp(x));
export type Telemetry = string | (() => string);
interface Cell {
  at: Point;
  size: Point;
  color: string | T.Color;
  info?: Telemetry;
}

/** Per-build ownership. Objects, shared materials and textures live exactly as long as this world. */
export class World {
  readonly group = new T.Group();
  readonly targets: T.Object3D[] = [];
  readonly labels: T.Sprite[] = [];
  /** Extra framing points for geometry that appears later in the animation. */
  readonly anchors: T.Vector3[] = [];
  private readonly cube = new T.BoxGeometry();
  private readonly edges = new T.EdgesGeometry(this.cube);
  private readonly pearl = new T.SphereGeometry(1, 10, 8);
  private readonly materials = new Map<string, T.Material>();
  private readonly textures = new Set<T.Texture>();
  private readonly geometries = new Set<T.BufferGeometry>([this.cube, this.edges, this.pearl]);
  private halo?: T.CanvasTexture;

  private material<M extends T.Material>(key: string, make: () => M): M {
    if (!this.materials.has(key)) this.materials.set(key, make());
    return this.materials.get(key) as M;
  }

  private add<O extends T.Object3D>(object: O, info?: Telemetry) {
    this.group.add(object);
    if (info) {
      object.userData.info = info;
      this.targets.push(object);
    }
    return object;
  }

  cells(cells: Cell[]) {
    const material = this.material('cells', () => new T.MeshStandardMaterial({
      roughness: 0.52, metalness: 0.13,
    }));
    const mesh = new T.InstancedMesh(this.cube, material, cells.length);
    const matrix = new T.Matrix4();
    cells.forEach(({ at, size, color }, i) => {
      mesh.setMatrixAt(i, matrix.makeScale(...size).setPosition(...at));
      mesh.setColorAt(i, new T.Color(color));
    });
    if (cells.some(cell => cell.info)) {
      mesh.userData.cells = cells;
      this.targets.push(mesh);
    }
    return this.add(mesh);
  }

  box(at: Point, size: Point, color: string, info?: Telemetry, opacity = 1) {
    const mat = this.material('box' + color + opacity, () => new T.MeshStandardMaterial({
      color, emissive: color, emissiveIntensity: 0.2, metalness: 0.15, roughness: 0.5,
      transparent: opacity < 1, opacity, depthWrite: opacity === 1,
    }));
    const box = this.add(new T.Mesh(this.cube, mat), info);
    box.position.set(...at);
    box.scale.set(...size);
    return box;
  }

  private ink(color: string, opacity: number) {
    return this.material('line' + color + opacity, () => new T.LineBasicMaterial({
      color, opacity, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
    }));
  }

  cage(at: Point, size: Point, color: string, opacity = 0.8) {
    const outline = this.add(new T.LineSegments(this.edges, this.ink(color, opacity)));
    outline.position.set(...at);
    outline.scale.set(...size);
    return outline;
  }

  line(points: T.Vector3[], color: string, opacity = 0.75, info?: Telemetry) {
    const geo = new T.BufferGeometry().setFromPoints(points);
    this.geometries.add(geo);
    return this.add(new T.Line(geo, this.ink(color, opacity)), info);
  }

  arc(a: Point, b: Point, lift: number, color: string, radius = 0, info?: Telemetry) {
    const start = vec(a), end = vec(b);
    const middle = start.clone().lerp(end, 0.5);
    middle.y += 2 * lift;
    const curve = new T.QuadraticBezierCurve3(start, middle, end);
    if (radius) {
      const geometry = new T.TubeGeometry(curve, 30, radius, 6, false);
      this.geometries.add(geometry);
      const mat = this.material('beam' + color, () => new T.MeshBasicMaterial({ color }));
      this.add(new T.Mesh(geometry, mat), info);
    } else {
      this.line(curve.getPoints(30), color, 0.56, info);
    }
    return curve;
  }

  private texture(canvas: HTMLCanvasElement) {
    const map = new T.CanvasTexture(canvas);
    map.colorSpace = T.SRGBColorSpace;
    this.textures.add(map);
    return map;
  }

  spark(color: string, radius = 0.08) {
    const mat = this.material('spark' + color, () => new T.MeshBasicMaterial({ color }));
    const spark = this.add(new T.Mesh(this.pearl, mat));
    spark.scale.setScalar(radius);
    if (!this.halo) {
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = 64;
      const ctx = canvas.getContext('2d')!;
      const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
      gradient.addColorStop(0, '#ffffff');
      gradient.addColorStop(0.28, '#ffffff66');
      gradient.addColorStop(1, '#ffffff00');
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, 64, 64);
      this.halo = this.texture(canvas);
    }
    const glow = this.material('halo' + color, () => new T.SpriteMaterial({
      map: this.halo, color, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
    }));
    const sprite = new T.Sprite(glow);
    sprite.scale.setScalar(9);
    spark.add(sprite);
    return spark;
  }

  label(at: Point, text: string, color = ice) {
    const material = this.material('label' + text + color, () => {
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d')!;
      const font = '600 32px monospace';
      ctx.font = font;
      canvas.width = Math.ceil(ctx.measureText(text).width) + 36;
      canvas.height = 56;
      ctx.font = font;
      ctx.fillStyle = '#060912dc';
      ctx.fillRect(0, 0, canvas.width, 56);
      ctx.fillStyle = color;
      ctx.textBaseline = 'middle';
      ctx.fillText(text, 18, 29);
      return new T.SpriteMaterial({ map: this.texture(canvas), depthTest: false, depthWrite: false });
    });
    const sprite = this.add(new T.Sprite(material));
    sprite.position.set(...at);
    sprite.renderOrder = 10;
    sprite.userData.aspect = material.map!.image.width / 56;
    this.labels.push(sprite);
    return sprite;
  }

  pick(ray: T.Raycaster) {
    for (const { object, instanceId } of ray.intersectObjects(this.targets, false)) {
      const info: Telemetry | undefined = instanceId == null ? object.userData.info :
        object.userData.cells[instanceId]?.info;
      if (info) return typeof info === 'function' ? info() : info;
    }
    return '';
  }

  dispose() {
    this.group.removeFromParent();
    this.group.traverse(obj => {
      if (obj instanceof T.InstancedMesh) obj.dispose();
    });
    this.geometries.forEach(geometry => geometry.dispose());
    this.materials.forEach(material => material.dispose());
    this.textures.forEach(texture => texture.dispose());
    this.group.clear();
    this.targets.length = this.labels.length = 0;
  }
}
