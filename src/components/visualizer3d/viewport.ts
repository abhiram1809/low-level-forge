import * as T from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { maximum, normalize, type Params, type SceneController, type SceneDefinition } from './types';
import { World, vec } from './world';

export interface ViewState {
  params: Params;
  metric: string;
  formula: string;
}

export function mountViewport(
  host: HTMLDivElement, tooltip: HTMLDivElement, definition: SceneDefinition, initial: Params,
  compact: boolean, changed: (state: ViewState) => void, onLost: () => void, onPin: () => void,
) {
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('webgl2', { antialias: true, alpha: false });
  if (!context) return null;
  const renderer = new T.WebGLRenderer({ canvas, context, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, compact ? 1.5 : 2));
  renderer.setClearColor('#060912');
  host.appendChild(canvas);

  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-10, 10, 8, -8, 0.1, 160);
  const orbit = new OrbitControls(camera, canvas);
  orbit.enableDamping = true;
  orbit.dampingFactor = 0.11;
  orbit.minZoom = 0.25;
  orbit.maxZoom = 12;
  orbit.maxPolarAngle = Math.PI * 0.87;
  scene.add(new T.HemisphereLight(0xc5e7ff, 0x24304f, 1.5));
  for (const [color, x, y, z, intensity] of [
    [0xffffff, 5, 12, 8, 2.25], [0x7dd3fc, -7, 5, 1, 1], [0xa78bfa, 1, 5, -9, 1.6],
  ]) {
    const light = new T.DirectionalLight(color, intensity);
    light.position.set(x, y, z);
    scene.add(light);
  }
  const grid = new T.GridHelper(64, 64, 0x24405c, 0x162b45);
  grid.material.transparent = true;
  grid.material.opacity = 0.38;
  grid.material.depthWrite = false;
  grid.position.y = -0.57;
  scene.add(grid);

  let world: World, controller: SceneController, params = initial;
  let phase = 0, playing = true, speed = 1, disposed = false, visible = true, dirty = true;
  let w = 1, h = 1, spanX = 1, spanY = 1;
  const direction = vec(definition.view).normalize();
  orbit.addEventListener('change', () => { dirty = true; });
  const center = new T.Vector3();
  const ray = new T.Raycaster();
  const pointer = new T.Vector2();
  let hover = false, pinned = false, dragging = false, downX = 0, downY = 0, lastPick = 0;

  function projection() {
    const height = Math.max(spanY, spanX * h / w);
    camera.top = height / 2;
    camera.bottom = -height / 2;
    camera.right = height * w / h / 2;
    camera.left = -camera.right;
    camera.updateProjectionMatrix();
    dirty = true;
  }

  function reset() {
    // Flush any pending pan/rotation damping before restoring the canonical pose.
    orbit.enableDamping = false;
    orbit.update();
    orbit.enableDamping = true;
    orbit.target.copy(center);
    camera.position.copy(center).addScaledVector(direction, 40);
    camera.zoom = 1;
    projection();
    orbit.update();
    hide();
  }

  function frame() {
    world.group.updateMatrixWorld(true);
    // Project individual objects before taking the union. This avoids the empty
    // corners of a single enclosing box around widely separated matrix tiles.
    const side = new T.Vector3().crossVectors(camera.up, direction).normalize();
    const up = new T.Vector3().crossVectors(direction, side);
    const basis = new T.Matrix4().makeBasis(side, up, direction);
    const inverse = basis.clone().transpose();
    const bounds = new T.Box3(), local = new T.Box3(), matrix = new T.Matrix4();
    const include = (point: T.Vector3) => bounds.expandByPoint(point.clone().applyMatrix4(inverse));
    for (const obj of world.group.children) {
      if (obj instanceof T.Sprite) {
        include(obj.position);
        continue;
      }
      if (!(obj instanceof T.Line || obj instanceof T.Mesh)) continue;
      const source = obj instanceof T.InstancedMesh ? obj : obj.geometry;
      if (!source.boundingBox) source.computeBoundingBox();
      if (!source.boundingBox) continue;
      matrix.multiplyMatrices(inverse, obj.matrixWorld);
      bounds.union(local.copy(source.boundingBox).applyMatrix4(matrix));
    }
    for (const point of world.anchors) include(point);
    bounds.getCenter(center).applyMatrix4(basis);
    const size = bounds.getSize(new T.Vector3());
    spanX = Math.max(5, size.x * 1.14);
    spanY = Math.max(4, size.y * 1.18);
    reset();
  }

  function hide() {
    pinned = false;
    tooltip.hidden = true;
    canvas.style.cursor = 'grab';
  }

  function rebuild(next: Params, refit: boolean) {
    world?.dispose();
    hide();
    params = next;
    phase = 0;
    world = new World();
    controller = definition.build(world, params);
    controller.animate(0);
    scene.add(world.group);
    if (refit) frame();
    dirty = true;
    const { metric, formula } = controller;
    changed({ params, metric, formula });
  }

  function advance(manual = false) {
    const key = definition.advance;
    if (key) {
      const control = definition.controls.find(c => c.key === key)!;
      const value = params[key] >= maximum(control, params) ? control.min : params[key] + 1;
      if (value !== params[key]) {
        rebuild({ ...params, [key]: value }, false);
        if (manual) phase = 0.78;
        return;
      }
    }
    phase = manual ? (phase + 0.125) % 1 : 0;
  }

  function resize() {
    w = Math.max(1, host.clientWidth);
    h = Math.max(1, host.clientHeight);
    renderer.setSize(w, h, false);
    projection();
    hide();
  }

  function inspect() {
    ray.params.Line.threshold = 0.1 * (camera.top - camera.bottom) / 10 / camera.zoom;
    ray.setFromCamera(pointer, camera);
    const info = world.pick(ray);
    tooltip.hidden = !info;
    canvas.style.cursor = info ? 'pointer' : 'grab';
    if (!info) return;
    if (tooltip.textContent !== info) tooltip.textContent = info;
    const x = (pointer.x + 1) * w / 2, y = (1 - pointer.y) * h / 2;
    tooltip.style.left = Math.max(4, Math.min(w - tooltip.offsetWidth - 5, x + 13)) + 'px';
    tooltip.style.top = Math.max(4, y + tooltip.offsetHeight + 20 < h ? y + 14 : y - tooltip.offsetHeight - 12) + 'px';
  }

  function move(event: PointerEvent) {
    const rect = canvas.getBoundingClientRect();
    pointer.set((event.clientX - rect.left) / rect.width * 2 - 1, 1 - (event.clientY - rect.top) / rect.height * 2);
    hover = true;
    dirty = true;
  }
  function down(event: PointerEvent) {
    dragging = true;
    downX = event.clientX;
    downY = event.clientY;
    tooltip.hidden = true;
  }
  function up(event: PointerEvent) {
    dragging = false;
    if (event.button === 0 && Math.hypot(event.clientX - downX, event.clientY - downY) < 5 && !pinned) {
      move(event);
      inspect();
      pinned = !tooltip.hidden;
      if (pinned) {
        playing = false;
        onPin();
      }
    } else hide();
  }
  function leave() {
    hover = false;
    if (!pinned) hide();
  }
  function cancel() {
    dragging = false;
    leave();
  }
  const listeners = new AbortController();
  const options = { signal: listeners.signal };
  canvas.addEventListener('pointerdown', down, options);
  canvas.addEventListener('pointermove', move, options);
  canvas.addEventListener('pointerup', up, options);
  canvas.addEventListener('pointerleave', leave, options);
  canvas.addEventListener('pointercancel', cancel, options);
  canvas.addEventListener('webglcontextlost', onLost, options);

  let raf = 0, lastTime = 0;
  function draw(time: number) {
    if (disposed || !visible) return;
    const elapsed = lastTime ? Math.min(0.1, (time - lastTime) / 1000) : 0;
    lastTime = time;
    const moved = orbit.update();
    if (playing || dirty || moved) {
      if (playing) {
        phase += elapsed * speed / definition.seconds;
        if (phase >= 1) advance();
      }
      controller.animate(phase);
      const unit = (camera.top - camera.bottom) / (camera.zoom * h);
      const labelHeight = unit * (compact || w < 460 ? 15 : 19);
      for (const sprite of world.labels) {
        sprite.scale.set(labelHeight * sprite.userData.aspect, labelHeight, 1);
      }
      renderer.render(scene, camera);
      if (hover && !dragging && !pinned && (dirty || time - lastPick > 80)) {
        inspect();
        lastPick = time;
      }
      dirty = false;
    }
    raf = requestAnimationFrame(draw);
  }

  function dispose() {
    disposed = true;
    cancelAnimationFrame(raf);
    observer.disconnect();
    visibility.disconnect();
    listeners.abort();
    orbit.dispose();
    world?.dispose();
    grid.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
    canvas.remove();
  }

  const observer = new ResizeObserver(resize);
  const visibility = new IntersectionObserver(([entry]) => {
    if (disposed || visible === entry.isIntersecting) return;
    visible = entry.isIntersecting;
    if (visible) {
      lastTime = 0;
      raf = requestAnimationFrame(draw);
    } else cancelAnimationFrame(raf);
  });
  try {
    resize();
    rebuild(initial, true);
    observer.observe(host);
    visibility.observe(host);
    raf = requestAnimationFrame(draw);
  } catch (error) {
    dispose();
    throw error;
  }
  return {
    dispose, reset,
    play(value: boolean) { playing = value; if (value && pinned) hide(); },
    speed(value: number) { speed = value; },
    step() { playing = false; hide(); advance(true); dirty = true; },
    set(key: string, value: number) {
      const refit = ['layoutMode', 'gridX', 'gridY', 'blockX', 'blockY', 'mode', 'blockSize', 'numElements'].includes(key);
      rebuild(normalize(definition, { ...params, [key]: value }), refit);
    },
  };
}
