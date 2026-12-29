import * as THREE from 'three';
import { TessellateModifier } from 'three/addons/modifiers/TessellateModifier.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { CoachMood } from './CoachAvatar';

export interface CoachAvatar3DInstance {
  group: THREE.Group;
  /** Elapsed time in seconds. Pointer coordinates are normalized to [-1, 1]. */
  update: (elapsed: number, mood: CoachMood, pointer?: { x: number; y: number }) => void;
  dispose: () => void;
}

const moods = {
  calm:    { level: 0, glow: 0x16f9bc, rim: 0x29dafa, core: 0xcafff7, speed: 0.24, scan: 0.29 },
  strict:  { level: 1, glow: 0xffb30b, rim: 0xff6826, core: 0xfff2a6, speed: 0.54, scan: 0.85 },
  brutal:  { level: 2, glow: 0xff174d, rim: 0xab5aff, core: 0xffbd44, speed: 1.05, scan: 1.26 },
  furious: { level: 3, glow: 0xff2308, rim: 0xff600b, core: 0xffed75, speed: 1.82, scan: 2.24 },
};

type Point = [number, number];
type Surface = (x: number, y: number) => number;
const tau = 2 * Math.PI;
const { clamp, lerp, smoothstep } = THREE.MathUtils;

// A curved display. Coordinates stay in helmet space so the optics follow
// the lens even when the entire head pitches or turns.
function visorMaterial(glow: THREE.Color, core: THREE.Color) {
  return new THREE.ShaderMaterial({
    uniforms: {
      glow: { value: glow }, core: { value: core }, gaze: { value: new THREE.Vector2() },
      tension: { value: 0 }, sweep: { value: 0 }, aperture: { value: 1 },
    },
    vertexShader: `
      varying vec2 panel;
      varying vec3 viewNormal;
      void main() {
        panel = position.xy;
        viewNormal = normalMatrix * normal;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      uniform vec3 glow, core;
      uniform vec2 gaze;
      uniform float tension, sweep, aperture;
      varying vec2 panel;
      varying vec3 viewNormal;
      float line(float d, float width) {
        float aa = max(fwidth(d), .001);
        return 1. - smoothstep(width - aa, width + aa, abs(d));
      }
      void main() {
        vec2 p = vec2(abs(panel.x), panel.y);
        float t = tension / 3.;
        float focus = smoothstep(0., 1.5, tension);
        vec2 eye = vec2(abs(panel.x - gaze.x) - .222, panel.y - gaze.y - .016);
        eye.y -= eye.x * (.035 + t * .432);
        // The relaxed lenses compress into tapered, inward-pointing slits.
        float h = mix(.093, .043, pow(t, .68)) * aperture;
        float w = mix(.094, .158, focus);
        float r = min(h, mix(.078, .014, focus));
        vec2 q = abs(eye) - vec2(w, h * (1. + eye.x * focus * 1.9)) + r;
        float d = length(max(q, 0.)) + min(max(q.x, q.y), 0.) - r;
        vec3 n = normalize(viewNormal);
        float edge = pow(1. - abs(n.z), 2.);
        vec3 col = vec3(.002, .006, .018) + edge * vec3(.07,.17,.31);
        float reflection = smoothstep(.53,.63, abs(n.x - .32*n.y));
        col += reflection * (.032 + .026*n.y) * vec3(.45,.75,1.);
        col += glow * (.012 + .06*edge + .007*cos(p.y*235.));
        col += glow * .15 * exp(-120.*abs(p.y - sweep));
        // Rangefinder ticks in the far corners and the bridge of the visor.
        vec2 target = p - vec2(.445,.004);
        float hud = line(length(target)-.041,.002) * step(.014, abs(target.y));
        hud += line(target.y,.002) * step(abs(target.x),.022);
        hud += line(target.x,.002) * step(abs(target.y),.011);
        hud += line(p.y + .114,.002) * step(p.x,.045) * step(.006,p.x);
        col += glow * hud * .62;
        float aa = max(.002, fwidth(d)*.64);
        float mask = 1. - smoothstep(-aa,aa,d);
        col += glow * (exp(-max(d,0.)*25.)*.58 + exp(-max(d,0.)*88.)*.65);
        col = mix(col, mix(glow, mix(core,vec3(1.),.66),smoothstep(.0,.023,-d)), mask);
        gl_FragColor = vec4(col, 1.);
        #include <colorspace_fragment>
      }`,
  });
}

export function buildCoachAvatar3DAstra(initialMood: CoachMood): CoachAvatar3DInstance {
  const group = new THREE.Group();
  group.name = 'Luna • Astra';
  function assembly(parent: THREE.Group, name: string) {
    const g = new THREE.Group();
    g.name = name;
    parent.add(g);
    return g;
  }
  const head = assembly(group, 'Gimbal');
  const helm = assembly(head, 'Helmet');
  const bust = assembly(group, 'Shoulder mantle');
  const halo = assembly(group, 'Orbital dial');
  const dial = assembly(halo, 'Rotating dial');

  const initial = moods[initialMood];
  const glow = new THREE.MeshBasicMaterial({ color: initial.glow, toneMapped: false });
  const rim = new THREE.MeshBasicMaterial({ color: initial.rim, toneMapped: false });
  const core = new THREE.MeshBasicMaterial({ color: initial.core, toneMapped: false });
  const glass = visorMaterial(glow.color, core.color);

  // Two soft studio strips give the satin metal readable edge reflections
  // without requiring an environment map in the host scene.
  function metal(color: number, metalness: number, roughness: number) {
    const mat = new THREE.MeshStandardMaterial({ color, metalness, roughness });
    mat.onBeforeCompile = shader => {
      shader.uniforms.lunaRim = { value: rim.color };
      shader.fragmentShader = 'uniform vec3 lunaRim;\n' + shader.fragmentShader.replace(
        '#include <opaque_fragment>', `
          vec3 v = normalize(vViewPosition);
          vec3 refl = reflect(-v, normal);
          float edge = pow(1. - max(dot(v,normal),0.), 3.);
          float strip = smoothstep(.79,.98,dot(refl,normalize(vec3(-.72,.76,.34))));
          outgoingLight += vec3(.54,.73,1.) * (strip * .21 + .07 * edge);
          outgoingLight += lunaRim * edge * .42;
          #include <opaque_fragment>`);
    };
    return mat;
  }
  const basalt = metal(0x121b30, .37, .42);
  const steel = metal(0x425574, .48, .34);
  const alloy = metal(0x95acc9, .54, .29);
  const pearl = metal(0xd4e4f5, .38, .31);
  const rubber = new THREE.MeshBasicMaterial({ color: 0x070d19 });

  function mesh(parent: THREE.Group, geo: THREE.BufferGeometry, mat: THREE.Material) {
    const part = new THREE.Mesh(geo, mat);
    parent.add(part);
    return part;
  }

  // Bend a chamfered extrusion around a shell. Transform normals with the
  // inverse transpose of the bend to preserve the bevel's hard boundaries.
  const tessellator = new TessellateModifier(.113, 7);
  function plate(parent: THREE.Group, mat: THREE.Material, path: Point[] | THREE.Shape,
                 front: Surface | number, depth = .034, bevel = .008) {
    const shape = Array.isArray(path) ? new THREE.Shape(path.map(([x,y]) => new THREE.Vector2(x,y))) : path;
    const raw = new THREE.ExtrudeGeometry(shape, {
      depth, bevelEnabled: bevel > 0, bevelThickness: bevel, bevelSize: bevel,
      bevelSegments: bevel > .008 ? 2 : 1, curveSegments: 16,
    });
    const geo = typeof front === 'number' ? raw : tessellator.modify(raw);
    if (geo !== raw) raw.dispose();
    const { position: p, normal: n } = geo.attributes;
    const normal = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), y = p.getY(i);
      const z = typeof front === 'number' ? front : front(x,y);
      p.setZ(i, z + p.getZ(i) - depth - bevel);
      if (typeof front === 'function') {
        const dx = (front(x+.001,y) - front(x-.001,y)) * 500;
        const dy = (front(x,y+.001) - front(x,y-.001)) * 500;
        normal.fromBufferAttribute(n,i);
        normal.x -= dx * normal.z;
        normal.y -= dy * normal.z;
        normal.normalize();
        n.setXYZ(i,normal.x,normal.y,normal.z);
      }
    }
    return mesh(parent, geo, mat);
  }

  // Horizontal cross sections specified by height, half-width and front/back Z.
  function shell(parent: THREE.Group, mat: THREE.Material, rows: [number,number,number,number][]) {
    const vertices: number[] = [], indices: number[] = [];
    const count = 32;
    rows.forEach(([y,width,front,back], row) => {
      for (let i = 0; i < count; i++) {
        const a = tau * i / count;
        vertices.push(width*Math.sin(a),y,lerp(back,front,.5+.5*Math.cos(a)));
        if (row === 0) continue;
        const j = row*count + i, k = row*count + (i+1)%count;
        indices.push(j-count,k-count,j,j,k-count,k);
      }
    });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    mesh(parent,geo,mat);
  }

  function pipe(parent: THREE.Group, mat: THREE.Material, points: [number,number,number][], radius: number) {
    const curve = new THREE.CatmullRomCurve3(points.map(p => new THREE.Vector3(...p)));
    mesh(parent,new THREE.TubeGeometry(curve, 20, radius, 8, false),mat);
  }
  function arc(parent: THREE.Group, mat: THREE.Material, radius: number, thickness: number,
               start = 0, span = tau) {
    const part = mesh(parent,new THREE.TorusGeometry(radius,thickness,6,Math.ceil(112*span/tau),span),mat);
    part.rotation.z = start;
    return part;
  }

  shell(helm, basalt, [
    [-.59,.02,.27,.23],[-.55,.202,.385,-.12],[-.405,.385,.418,-.34],
    [-.18,.525,.433,-.47],[.06,.579,.463,-.528],[.285,.555,.452,-.498],
    [.47,.462,.391,-.403],[.585,.314,.266,-.282],[.643,.159,.13,-.141],[.655,0,0,0],
  ]);

  const lens: Surface = (x,y) => .587 - .78*x*x - .46*y*y;
  const crown: Surface = (x,y) => .651 - .84*x*x - .96*y*y - 1.4*Math.max(0,y-.38)**2;
  const jaw: Surface = (x,y) => .61 - .86*x*x - .59*y*y;
  const mirror = (path: Point[]): Point[] => [...path, ...path.slice(1,-1).reverse().map(([x,y]):Point => [-x,y])];
  const windowPath = mirror([[0,.192],[.316,.247],[.482,.207],[.535,.136],
    [.528,-.059],[.424,-.157],[.274,-.207],[.128,-.161],[0,-.125]]);
  plate(helm, steel, windowPath, (x,y) => lens(x,y)-.012, .16,.055);
  plate(helm, rubber, windowPath, (x,y) => lens(x,y)+.009,.08,.026);
  plate(helm, glass, windowPath, (x,y) => lens(x,y)+.015,.027,.006);

  // Keel, brow shield and inlaid crescent with its companion star.
  plate(helm, steel, mirror([[0,.649],[.158,.618],[.274,.556],[.18,.264],
    [.086,.18],[0,.141]]), crown,.105,.016);
  plate(helm, basalt, mirror([[0,.636],[.141,.605],[.211,.548],[.149,.28],
    [.075,.207],[0,.17]]), (x,y) => crown(x,y)+.014,.043,.008);
  const moon = new THREE.Shape();
  moon.moveTo(.051,.516);
  moon.bezierCurveTo(-.135,.55,-.176,.292,-.002,.278);
  moon.bezierCurveTo(.063,.273,.105,.324,.114,.375);
  moon.bezierCurveTo(.012,.291,-.099,.44,.051,.516);
  plate(helm, glow, moon, (x,y) => crown(x,y)+.041,.027,.004);
  plate(helm, core, [[.066,.479],[.078,.445],[.11,.431],[.078,.419],
    [.066,.386],[.054,.419],[.022,.431],[.054,.445]], (x,y) => crown(x,y)+.046,.023,.001);


  const brows: THREE.Mesh[] = [];
  const vanes: THREE.Group[] = [];
  for (const s of [-1, 1]) {
    const side = assembly(helm, 'Temple');
    side.scale.x = s;
    plate(side, alloy, [[.177,.605],[.323,.564],[.439,.474],[.534,.32],
      [.56,.19],[.475,.21],[.306,.26],[.184,.23],[.234,.4],[.261,.546]], crown,.143,.014);
    plate(side, pearl, [[.277,.536],[.408,.455],[.505,.314],[.528,.239],
      [.427,.272],[.292,.316],[.248,.359]], (x,y) => crown(x,y)+.013,.028,.005);
    plate(side, basalt, [[.231,.3],[.289,.287],[.446,.254],[.489,.231],
      [.317,.262],[.213,.26]], (x,y) => crown(x,y)+.017,.028,.003);
    plate(side, glow, [[.227,.302],[.381,.268],[.291,.277],[.22,.279]],
      (x,y) => crown(x,y)+.022,.015,.001);

    // Morph from a lifted, nearly level brow to a locked V. Re-wrap the
    // lowered end around the visor to avoid intersecting the display.
    const brow = assembly(head, 'Actuated supraorbital rail');
    brow.scale.x = s;
    const rail: Point[] = [[.024,.154],[.178,.221],[.325,.245],[.484,.198],
      [.46,.16],[.289,.157],[.112,.134],[.048,.123]];
    const underside: Point[] = [[.054,.124],[.29,.157],[.445,.159],[.347,.146],[.124,.121],[.066,.108]];
    for (const [outline, mat, lift] of [[rail, steel, .077],[underside,glow,.059]] as const) {
      const part = plate(brow,mat,outline,(x,y) => lens(x,y)+lift,.055,mat===steel ? .01 : .002);
      const geo = part.geometry;
      const position = geo.getAttribute('position');
      const locked = position.clone();
      for (let i=0; i<position.count; i++) {
        const x = position.getX(i), y = position.getY(i);
        const newY = y + (x-.353)*.47;
        locked.setXYZ(i,x,newY,position.getZ(i) + lens(x,newY)-lens(x,y));
      }
      geo.morphAttributes.position = [locked];
      part.updateMorphTargets();
      brows.push(part);
    }

    // The cheekbone rides over the jaw hinge and tucks under the lens gasket.
    plate(side, alloy, [[.518,-.078],[.512,-.229],[.386,-.413],[.215,-.546],
      [.125,-.489],[.249,-.37],[.282,-.237],[.435,-.184]], jaw,.138,.015);
    plate(side, pearl, [[.492,-.149],[.479,-.236],[.373,-.382],[.21,-.506],
      [.19,-.483],[.301,-.349],[.325,-.235]], (x,y) => jaw(x,y)+.014,.033,.008);
    plate(side, steel, [[.46,-.183],[.41,-.262],[.321,-.31],[.344,-.241]],
      (x,y) => jaw(x,y)+.025,.014,.003);
    plate(side, glow, [[.445,-.204],[.408,-.247],[.348,-.276],[.358,-.248]],
      (x,y) => jaw(x,y)+.032,.012,.001);

    const pod = assembly(side,'Receiver');
    pod.position.set(.577,-.022,.024);
    pod.rotation.y = .87;
    const pad: Point[] = [[-.138,.123],[-.066,.223],[.083,.217],[.174,.106],
      [.161,-.099],[.068,-.209],[-.078,-.209],[-.147,-.124]];
    plate(pod,rubber,pad,.094,.236,.028);
    plate(pod,steel,pad,.132,.107,.016);
    plate(pod,basalt,pad.map(([x,y]) => [x*.91,y*.9]),.15,.024,.007);
    arc(pod,alloy,.114,.014).position.z = .154;
    arc(pod,rim,.091,.009,-2.3,4.6).position.z = .16;
    const driver = mesh(pod,new THREE.CylinderGeometry(.066,.071,.026,8),steel);
    driver.rotation.x = Math.PI/2;
    driver.position.z = .16;
    plate(pod,glow,[[-.018,.041],[.018,.028],[.018,-.041],[-.018,-.028]],.183,.018,.003);
    plate(pod,glow,[[.132,.099],[.153,.077],[.15,-.073],[.129,-.091]],.151,.027,.003);

    // Folded thermal shutters fan out behind the receivers under load.
    const bank = assembly(head, 'Radiator');
    bank.scale.x = s;
    bank.position.set(s*.511,.088,-.124);
    vanes.push(bank);
    for (let j=0; j<3; j++) {
      const fin = assembly(bank,'Louver');
      fin.rotation.z = -.46*j;
      const len = .486 - j*.055;
      plate(fin,steel,[[-.071,0],[-.057,len*.69],[.032,len],[.063,len*.47],[.042,0]],
        .021,.079,.009);
      plate(fin,glow,[[-.039,.079],[-.033,len*.69],[.027,len*.956],[.026,len*.43],[.013,.079]],
        .034,.022,.003);
      plate(fin,core,[[-.013,.136],[-.009,len*.715],[.012,len*.84],[.009,.119]],.039,.012,.002);
    }
  }

  plate(helm,basalt,mirror([[0,-.141],[.143,-.187],[.264,-.234],[.234,-.36],
    [.112,-.516],[0,-.546]]),jaw,.13,.011);
  plate(helm,steel,mirror([[0,-.15],[.118,-.199],[.191,-.232],[.134,-.258],
    [0,-.219]]),(x,y)=>jaw(x,y)+.02,.018,.004);
  for (let i=0; i<3; i++) {
    const y = -.27 - i*.047, w = .174 - i*.023;
    plate(helm,rubber,mirror([[0,y+.011],[w,y-.018],[w-.021,y-.044],[0,y-.023]]),
      (x,h) => jaw(x,h)+.016,.019,.003);
    plate(helm,steel,mirror([[0,y+.011],[w,y-.018],[w-.011,y-.026],[0,y+.002]]),
      (x,h) => jaw(x,h)+.021,.016,.001);
  }
  plate(helm,alloy,mirror([[0,-.473],[.144,-.42],[.239,-.438],[.192,-.53],
    [.081,-.592],[0,-.599]]),(x,y)=>jaw(x,y)+.049,.115,.014);
  plate(helm,steel,mirror([[0,-.488],[.137,-.45],[.097,-.527],[0,-.558]]),
    (x,y)=>jaw(x,y)+.065,.028,.006);

  const boom: [number,number,number][] = [[-.656,-.11,.176],[-.608,-.284,.28],
    [-.438,-.39,.514],[-.253,-.414,.635],[-.16,-.407,.656]];
  pipe(helm,rubber,boom,.029);
  pipe(helm,alloy,boom.map(([x,y,z]) => [x,y+.011,z+.012]),.017);
  plate(helm,basalt,[[-.241,-.374],[-.139,-.357],[-.086,-.386],[-.094,-.431],
    [-.206,-.452],[-.244,-.426]],.701,.093,.014);
  plate(helm,glow,[[-.172,-.392],[-.125,-.385],[-.122,-.416],[-.17,-.423]],.71,.018,.005);

  // Neck seals, articulated collar, swept shoulder shells and reactor.
  shell(bust,rubber,[[-.708,.34,.224,-.25],[-.38,.312,.263,-.29],[-.09,.264,.217,-.248]]);
  for (let i=0; i<3; i++) {
    const band = arc(bust,i===1 ? glow : steel,.292,.021);
    band.rotation.x = Math.PI/2;
    band.position.y = -.36 - i*.057;
  }
  const chest: Surface = (x,y) => .421 - .53*x*x - .68*(y+.645)**2;
  plate(bust,basalt,mirror([[0,-.563],[.439,-.331],[.683,-.452],[.709,-.687],
    [.464,-.848],[.214,-.94],[0,-.963]]),chest,.378,.024);
  for (const s of [-1,1]) {
    const side = assembly(bust,'Pauldron');
    side.scale.x = s;
    plate(side,steel,[[.197,-.55],[.357,-.244],[.478,-.224],[.602,-.387],
      [.488,-.592],[.147,-.776],[.061,-.662]],chest,.326,.021);
    plate(side,basalt,[[.11,-.642],[.354,-.424],[.445,-.274],[.472,-.324],
      [.419,-.502],[.163,-.695]],(x,y)=>chest(x,y)+.032,.199,.011);
    plate(side,rim,[[.154,-.647],[.365,-.476],[.436,-.368],[.39,-.501],[.18,-.682]],
      (x,y)=>chest(x,y)+.043,.032,.004);
    plate(side,alloy,[[.443,-.5],[.552,-.351],[.71,-.37],[.849,-.451],
      [.898,-.545],[.78,-.671],[.586,-.743],[.477,-.69]],chest,.25,.021);
    plate(side,pearl,[[.47,-.5],[.572,-.369],[.702,-.39],[.862,-.491],
      [.695,-.484],[.54,-.579]],(x,y)=>chest(x,y)+.026,.051,.009);
    plate(side,basalt,[[.523,-.633],[.694,-.51],[.882,-.529],[.763,-.659],[.603,-.716]],
      (x,y)=>chest(x,y)+.031,.052,.009);
    for (let i=0; i<3; i++) {
      const x = .601+.062*i, y = -.654+.032*i;
      plate(side,i===2 ? core : glow,[[x,y],[x+.03,y+.055],[x+.062,y+.07],[x+.033,y+.015]],
        (x,y)=>chest(x,y)+.041,.013,.002);
    }
    plate(side,steel,[[.057,-.726],[.43,-.557],[.459,-.72],[.334,-.818],
      [.131,-.883]],(x,y)=>chest(x,y)+.044,.119,.013);
    plate(side,alloy,[[.127,-.751],[.42,-.599],[.366,-.698],[.201,-.802]],
      (x,y)=>chest(x,y)+.059,.024,.006);
  }
  const kite: Point[] = [[0,-.559],[.166,-.703],[0,-.898],[-.166,-.703]];
  for (const [scale,mat,z] of [[1,alloy,.475],[.87,basalt,.495],[.65,glow,.51],[.39,core,.53]] as const) {
    plate(bust,mat,kite.map(([x,y])=>[x*scale,(y+.716)*scale-.716]),z,.064,.009);
  }
  const reactor = new THREE.PointLight(initial.glow,.084,.84,1.6);
  reactor.position.set(0,-.552,.661);
  group.add(reactor);


  halo.position.set(0,.074,-.155);
  arc(halo,steel,1.065,.019);
  arc(halo,rim,1.065,.009).position.z = .018;
  for (let i=0; i<3; i++) {
    const a = i*tau/3;
    arc(dial,glow,1.009,.009,a+.13,1.37);
    arc(dial,core,1.01,.013,a+1.57,.124);
    for (let j=0; j<5; j++) {
      arc(dial,glow,1.009,.014,a+1.77+j*.058,.019);
    }
  }
  const nodes = [0,1,2].map(i => {
    const satellite = assembly(dial,'Tensor node');
    const a = i*tau/3;
    satellite.position.set(1.028*Math.cos(a),1.028*Math.sin(a),.055);
    mesh(satellite,new THREE.OctahedronGeometry(.073),steel);
    mesh(satellite,new THREE.OctahedronGeometry(.055),core).position.z = .049;
    return satellite;
  });

  // Batch stationary hardware by material in each moving assembly. Every
  // source geometry belongs to just one mesh and is released after baking.
  function batch(root: THREE.Group) {
    root.updateWorldMatrix(true,true);
    const inverse = root.matrixWorld.clone().invert();
    const batches = new Map<THREE.Material, THREE.BufferGeometry[]>();
    root.traverse(obj => {
      if (!(obj instanceof THREE.Mesh)) return;
      const transform = new THREE.Matrix4().multiplyMatrices(inverse,obj.matrixWorld);
      const geo = obj.geometry.index ? obj.geometry.toNonIndexed() : obj.geometry;
      if (geo !== obj.geometry) obj.geometry.dispose();
      geo.applyMatrix4(transform);
      geo.deleteAttribute('uv');
      // Baking a mirrored assembly reverses its triangle winding.
      if (transform.determinant() < 0) {
        for (const attribute of Object.values(geo.attributes) as THREE.BufferAttribute[]) {
          const a = attribute.array, n = attribute.itemSize;
          for (let i=0; i<a.length; i+=3*n) {
            for (let j=i; j<i+n; j++) [a[j],a[j+n]] = [a[j+n],a[j]];
          }
        }
      }
      const list = batches.get(obj.material) ?? [];
      list.push(geo);
      batches.set(obj.material,list);
    });
    root.clear();
    batches.forEach((list,mat) => {
      mesh(root,mergeGeometries(list),mat);
      list.forEach(g => g.dispose());
    });
  }
  batch(helm);
  batch(bust);
  for (const fin of vanes) batch(fin);
  // Keep the orbiting gems independent of the dial's baked geometry.
  dial.remove(...nodes);
  batch(dial);
  dial.add(...nodes);

  // Local light scatter, independent of any post-processing on the page.
  function aura(parent: THREE.Group, color: THREE.Color, radius: number, strength: number, ring = false) {
    const mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { tint: { value: color }, gain: { value: strength }, ring: { value: ring } },
      vertexShader: `varying vec2 coord;
        void main() {
          coord = uv * 2. - 1.;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
        }`,
      fragmentShader: `varying vec2 coord;
        uniform vec3 tint;
        uniform float gain;
        uniform bool ring;
        void main() {
          float d = length(coord);
          float scatter = ring ? exp(-35. * abs(d - .957)) * (1. - smoothstep(.97,1.,d))
                               : pow(max(0.,1.-d),2.);
          gl_FragColor = vec4(tint, gain * scatter);
          #include <colorspace_fragment>
        }`,
    });
    const surface = ring ? new THREE.RingGeometry(.94,radius,96) : new THREE.CircleGeometry(radius,32);
    const haze = mesh(parent,surface,mat);
    haze.renderOrder = 1;
    return haze;
  }
  aura(halo,rim.color,1.113,.44,true).position.z = .032;
  const corona = aura(head,glow.color,.244,.49);
  corona.position.set(0,.395,.57);
  corona.rotation.x = -.62;
  const bloom = aura(group,glow.color,.216,.57);
  bloom.position.set(0,-.716,.56);
  const targetColor = new THREE.Color();
  let level: number = initial.level, speed: number = initial.speed, scan: number = initial.scan;
  let last: number | undefined, orbit = .54, phase = 0, breath = 0;
  let px = 0, py = 0;
  const uniforms = glass.uniforms;
  function update(elapsed: number, mood: CoachMood, pointer?: { x: number; y: number }) {
    const dt = last === undefined ? 0 : clamp(elapsed-last,0,.1);
    last = elapsed;
    const target = moods[mood];
    const ease = 1 - Math.exp(-dt*9);
    level = lerp(level,target.level,ease);
    speed = lerp(speed,target.speed,ease);
    scan = lerp(scan,target.scan,ease);
    glow.color.lerp(targetColor.setHex(target.glow),ease);
    core.color.lerp(targetColor.setHex(target.core),ease);
    rim.color.lerp(targetColor.setHex(target.rim),ease);
    px = lerp(px,clamp(pointer?.x ?? 0,-1,1),ease);
    py = lerp(py,clamp(pointer?.y ?? 0,-1,1),ease);
    phase = (phase+dt*scan)%1;
    orbit += dt*speed;
    breath += dt*(1.65+level*.63);
    const inhale = Math.sin(breath);
    const heat = smoothstep(level,2,3);
    const strike = smoothstep(level,1,2);
    const jitter = heat*.006*Math.sin(71*elapsed);
    const tilt = strike*(.07+.024*Math.sin(breath*1.7));
    head.position.set(jitter,.217+.014*inhale-.026*strike,.029*strike);
    head.rotation.set(.094*strike-.148*py+.016*inhale+jitter,
      .285*px+.047*Math.sin(.69*breath),tilt-.031*px+jitter);
    bust.position.y = .008*inhale;
    bust.rotation.y = px*.064;
    halo.rotation.set(.057+.025*Math.sin(orbit),-.083+.05*Math.cos(orbit),0);
    dial.rotation.z = -orbit;
    nodes.forEach((node,i) => { node.rotation.y = .52*Math.sin(orbit*3+i); });
    for (const part of brows) part.morphTargetInfluences![0] = level/3;
    uniforms.tension.value = level;
    uniforms.gaze.value.set(.032*px,.023*py);
    uniforms.sweep.value = .22-.45*phase;
    const blink = 1 - smoothstep(Math.abs(elapsed%4.9-4.56),0,.115);
    uniforms.aperture.value = 1 - blink*.9*(1-strike);
    vanes.forEach((bank,i) => {
      bank.visible = heat > .015;
      bank.scale.y = .18 + heat*(.82+.036*Math.sin(elapsed*24+i));
      bank.rotation.z = (i===0 ? 1 : -1)*(.31+.17*heat+jitter);
    });
    bloom.position.y = bust.position.y-.716;
    reactor.color.copy(glow.color);
    reactor.intensity = .071+.014*inhale+heat*(.15+.055*Math.sin(elapsed*33));
  }

  update(0,initialMood);
  return {
    group, update,
    dispose() {
      const materials = new Set<THREE.Material>();
      group.traverse(obj => {
        if (obj instanceof THREE.Mesh) {
          obj.geometry.dispose();
          materials.add(obj.material);
        }
      });
      materials.forEach(material => material.dispose());
      reactor.dispose();
      group.clear();
    },
  };
}
