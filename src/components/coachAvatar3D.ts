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
  calm:    { level: 0, glow: 0x20edb2, rim: 0x29dafa, core: 0xcafff7, speed: 0.24 },
  strict:  { level: 1, glow: 0xffb30b, rim: 0xff6826, core: 0xfff2a6, speed: 0.54 },
  brutal:  { level: 2, glow: 0xfa44cc, rim: 0x9b67ff, core: 0xffd5fd, speed: 1.05 },
  furious: { level: 3, glow: 0xff4054, rim: 0xff8637, core: 0xffed75, speed: 1.82 },
};

type Point = [number, number];
type Surface = (x: number, y: number) => number;
const tau = 2 * Math.PI;
const { clamp, lerp, smoothstep } = THREE.MathUtils;

const portraitVertex = `
  varying vec3 local, viewNormal, toEye;
  attribute vec3 strand;
  varying vec3 fibre;
  void main() {
    fibre = strand;
    local = position;
    viewNormal = normalMatrix * normal;
    vec4 mv = modelViewMatrix * vec4(position, 1.);
    toEye = -mv.xyz;
    gl_Position = projectionMatrix * mv;
  }`;

// Paint once in iris space. The red and green channels store the jewel and
// crescent masks, blue holds the white reflections. Both eyes sample the same
// mip chain, so tracking, blinks and palette transitions need no uploads.
function paintIris() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  const radius = canvas.width/2;
  ctx.translate(radius,radius);
  ctx.scale(radius,radius);
  function oval(x: number, y: number, w: number, h: number, fill: string | CanvasGradient) {
    ctx.fillStyle = fill;
    ctx.beginPath();
    ctx.ellipse(x,y,w,h,0,0,tau);
    ctx.fill();
  }
  ctx.fillStyle = '#000';
  ctx.fillRect(-1,-1,2,2);
  const jewel = ctx.createLinearGradient(0,-.86,0,.94);
  jewel.addColorStop(0,'#090000');
  jewel.addColorStop(.36,'#220000');
  jewel.addColorStop(.62,'#890000');
  jewel.addColorStop(.85,'#ff2200');
  jewel.addColorStop(1,'#ff9900');
  oval(0,0,.9,.93,jewel);
  ctx.fillStyle = '#ff6700';
  ctx.beginPath();
  ctx.moveTo(-.79,.18);
  ctx.bezierCurveTo(-.66,1.09,.66,1.09,.79,.18);
  ctx.bezierCurveTo(.41,.71,-.41,.71,-.79,.18);
  ctx.fill();
  for (let i=-6;i<=6;i++) {
    ctx.save();
    ctx.rotate(i*.208);
    oval(0,.72,.016,i%2 ? .068 : .125,'#ffcd0066');
    ctx.restore();
  }
  oval(0,-.09,.47,.64,'#8d0000');
  oval(0,-.13,.445,.61,'#040000');
  const reflection = ctx.createLinearGradient(0,-.76,0,.075);
  reflection.addColorStop(0,'#020000');
  reflection.addColorStop(.71,'#090005');
  reflection.addColorStop(1,'#230008');
  oval(0,-.36,.8,.43,reflection);
  oval(-.34,-.292,.253,.224,'#0000ff');
  oval(.11,-.51,.09,.08,'#0000ff');
  oval(-.49,.44,.074,.062,'#0000ff');
  ctx.fillStyle = '#0000ff';
  ctx.translate(.43,.31);
  for (let i=0;i<4;i++) {
    ctx.beginPath();
    ctx.moveTo(0,-.214);
    ctx.quadraticCurveTo(.027,-.026,.214,0);
    ctx.lineTo(0,0);
    ctx.fill();
    ctx.rotate(Math.PI/2);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.NoColorSpace;
  return texture;
}

function faceMaterial(glow: THREE.Color, core: THREE.Color, rim: THREE.Color) {
  const skin = new THREE.MeshStandardMaterial({
    color: 0xffe8de, metalness: .02, roughness: .78, toneMapped: false,
  });
  const uniforms = {
    glow: { value: glow }, core: { value: core }, rim: { value: rim },
    irisArt: { value: paintIris() }, gaze: { value: new THREE.Vector2() },
    tension: { value: 0 }, blink: { value: 0 },
  };
  skin.onBeforeCompile = shader => {
    Object.assign(shader.uniforms,uniforms);
    shader.vertexShader = 'varying vec3 local;\n' + shader.vertexShader.replace(
      '#include <begin_vertex>', '#include <begin_vertex>\nlocal = position;');
    shader.fragmentShader = `
      varying vec3 local;
      uniform vec3 glow, core, rim;
      uniform sampler2D irisArt;
      uniform vec2 gaze;
      uniform float tension, blink;
      float ink(float d) {
        float aa = max(.0008, fwidth(d)*.54);
        return 1. - smoothstep(-aa, aa, d);
      }
      float stroke(vec2 p, vec2 a, vec2 b, float radius) {
        vec2 ab = b-a;
        return ink(length(p-a-ab*clamp(dot(p-a,ab)/dot(ab,ab),0.,1.))-radius);
      }
      float blush(vec2 p) { return exp(-dot(p,p)); }
    ` + shader.fragmentShader.replace('#include <opaque_fragment>', `
      {
        vec2 p = vec2(abs(local.x),local.y);
        float edge = 1. - clamp(dot(normal,normalize(vViewPosition)),0.,1.);
        float shadow = smoothstep(.117,.35,p.y + .45*p.x*p.x);
        vec3 col = mix(diffuse,outgoingLight,.3) + vec3(.068,.036,.024);
        col = mix(col,vec3(.92,.45,.49),.45*edge+.4*shadow);
        col += rim * pow(edge,3.) * .32;
        vec3 liner = vec3(.019,.009,.038);
        float focus = smoothstep(0.,1.,tension);
        float glare = smoothstep(1.,2.,tension);
        float heat = smoothstep(2.,3.,tension);
        float small = smoothstep(.013,.051,fwidth(local.y));

        // Rosy cheeks, inset circuit trace and a tiny peach button nose.
        vec2 cheek = p-vec2(.334,-.287);
        col = mix(col,vec3(1.,.152,.241),(.56+.27*heat)*blush(cheek/vec2(.149,.077)));
        for (int i=-1; i<=1; ++i) {
          vec2 mark = cheek-vec2(.038*float(i),.0);
          col = mix(col,vec3(.96,.081,.17),.79*stroke(mark,vec2(-.009,-.015),vec2(.009,.015),.005));
        }
        col = mix(col,vec3(.78,.29,.28),.45*blush((p-vec2(.0,-.285))/vec2(.025,.012)));
        col += .17*blush((p-vec2(.0,-.263))/vec2(.017,.012));
        float joint = max(stroke(p,vec2(.561,-.189),vec2(.405,-.323),.004),
                          stroke(p,vec2(.405,-.323),vec2(.347,-.5),.004));
        col = mix(col,vec3(.22,.076,.17),joint*.52);
        col = mix(col,liner,stroke(p,vec2(.405,-.323),vec2(.454,-.281),.014));
        col = mix(col,glow,stroke(p,vec2(.405,-.323),vec2(.454,-.281),.009));

        // Round lids converge onto a happy closed arc, independently of gaze.
        float x = (p.x-.25)/.185;
        float u = clamp(x,-1.,1.);
        float arc = sqrt(max(.0,1.-u*u));
        float tilt = -.009+.02*focus+.033*glare+.007*heat;
        float height = .182-.03*focus-.032*glare+.019*heat;
        float top = -.103 + tilt*u + height*arc;
        float bottom = -.103 + tilt*u*pow(abs(u),4.) - (.133-.009*focus+.009*heat)*arc;
        float closed = -.134+.074*(1.-u*u);
        top = mix(top,closed,blink);
        bottom = mix(bottom,closed,blink);
        float width = abs(p.x-.25)-.185;
        float eye = (1.-smoothstep(.76,.97,blink)) * ink(max(max(p.y-top,bottom-p.y),width));
        vec3 sclera = mix(vec3(.57,.48,.68),vec3(1.),smoothstep(.0,.077,top-p.y));
        vec2 q = (vec2(local.x-sign(local.x)*.239,p.y+.081+.016*focus)-gaze)
                 / (vec2(.148,.174)*(1.-.044*heat-.039*glare));
        vec3 paint = texture2D(irisArt,q*.5+.5).rgb;
        vec3 iris = liner*.62 + glow*paint.r + core*paint.g;
        iris = mix(iris,vec3(1.),paint.b);
        col = mix(col,mix(sclera,iris,ink(length(q)-1.)),eye);

        // Velvet lash line with two tapered flicks at the outer corner.
        float lash = .005+.011*arc+.004*u+.005*small;
        float upper = ink(max(abs(p.y-top-.33*lash)-lash,width));
        float lower = ink(max(abs(p.y-bottom)-.004-.002*u,width));
        float root = -.103+.83*tilt+.55*height;
        vec2 wing = vec2(p.x-.404,p.y-mix(root,-.114,blink));
        float flick = ink(max(abs(wing.y+.009-.063*wing.x-5.*wing.x*wing.x)-.021+.31*wing.x,
                              max(-.011-wing.x,wing.x-.067)));
        float tip = ink(max(abs(wing.y+.044-.099*wing.x)-.015+.23*wing.x,
                            max(-.001-wing.x,wing.x-.059)))*(1.-blink);
        col = mix(col,liner,max(max(upper,max(tip,flick)),lower*.58));
        float b = clamp((p.x-.097)/.283,0.,1.);
        float browY = .142+.031*sin(b*3.14159)-.012*b
                    - (1.-b)*(.038*focus+.067*glare+.02*heat);
        float weight = .003+.008*sin(pow(b,.73)*3.14159)+.003*small;
        float brow = ink(max(abs(p.y-browY)-weight,abs(p.x-.2385)-.1415));
        col = mix(col,vec3(.17,.078,.155),brow);

        // Smile, pout, single fang and an open, rosy battle cry.
        float halfLip = .085-.016*focus+.022*glare+.009*heat;
        float m = local.x/halfLip;
        float mid = -.388+.014*focus+.009*glare;
        float curve = mid+(.032-.037*focus-.017*glare)*m*m;
        float gap = (.021*glare+.047*heat)*sqrt(max(0.,1.-m*m));
        float lip = ink(max(abs(p.y-curve)-gap-.009-.008*small+.004*m*m,p.x-halfLip));
        vec3 mouth = mix(vec3(.117,.019,.046),vec3(1.,.196,.268),
                         smoothstep(.012,.038,mid-p.y-.019*m*m));
        float fang = ink(abs(local.x-.039)+.53*(curve+gap-p.y)-.022);
        mouth = mix(mouth,vec3(1.,.964,.93),fang*glare*ink(p.y-curve-gap+.002));
        col = mix(col,mouth,lip);
        outgoingLight = col;
      }
      #include <opaque_fragment>
    `);
  };
  return { skin, uniforms };
}

// Each lock is a tapered, flattened tube. The two extra coordinates describe
// the cut across the lock and its distance from the root for dyed tips.
function hairMaterial(rim: THREE.Color, glow: THREE.Color) {
  return new THREE.ShaderMaterial({
    uniforms: { rim: { value: rim }, glow: { value: glow } },
    vertexShader: portraitVertex,
    fragmentShader: `
      varying vec3 local, viewNormal, toEye, fibre;
      uniform vec3 rim, glow;
      void main() {
        vec3 n = normalize(viewNormal);
        float edge = 1.-clamp(dot(n,normalize(toEye)),0.,1.);
        float light = dot(n,normalize(vec3(-.35,.68,.74)));
        float cut = fibre.x;
        float crown = smoothstep(-.32,.79,local.y);
        float diffuse = smoothstep(-.54,.91,light);
        vec3 dusk = mix(vec3(.034,.026,.116),vec3(.167,.142,.36),crown);
        vec3 lilac = mix(vec3(.175,.145,.45),vec3(.618,.567,.976),crown);
        vec3 col = mix(dusk,lilac,diffuse);
        // Broad satin reflection crossed by a broken band of fine highlights.
        float sheen = abs(light-.89+.055*cos(cut*5.));
        col += vec3(.147,.123,.135)*(1.-smoothstep(.01,.15,sheen))*smoothstep(.25,.75,n.z);
        float shine = abs(local.y-.394-.04*cut-.31*local.x*local.x);
        col += vec3(.29,.24,.25)*(1.-smoothstep(.005,.052,shine))
              * smoothstep(.3,.84,n.z)*smoothstep(.2,.42,local.z);
        col += vec3(.156,.119,.158)*(1.-smoothstep(.01,.065,abs(cut+.57)));
        col *= 1.-.49*smoothstep(.6,.99,abs(cut));
        col += mix(vec3(.4,.25,.56),rim,.54)*(.62*pow(edge,2.4));
        float tip = smoothstep(.56,.98,fibre.y);
        float stripe = (1.-smoothstep(.018,.088,abs(cut-.54))) * smoothstep(.22,.64,fibre.y);
        col = mix(col,mix(rim,glow,tip),.85*fibre.z*tip);
        col += glow * fibre.z * (.48*stripe+.24*tip);
        gl_FragColor = vec4(col,1.);
        #include <colorspace_fragment>
      }`,
  });
}

// Interpolate cross-sections with a uniform Catmull-Rom spline. Keep the
// control points explicit so the jaw and the fringe can be sculpted separately.
type Section = [height: number, halfWidth: number, front: number, back: number];
type Lock = [x: number, y: number, z: number, halfWidth: number, depth: number];
function loft(rows: Section[], sides: number): THREE.BufferGeometry;
function loft(rows: Lock[], sides: number, dye: number): THREE.BufferGeometry;
function loft(rows: Section[] | Lock[], sides: number, dye?: number) {
  const positions: number[] = [], indices: number[] = [], strands: number[] = [];
  const steps = (rows.length-1)*5;
  function sample(t: number, component: number) {
    const h = clamp(t,0,1)*(rows.length-1);
    const i = Math.min(Math.floor(h),rows.length-2);
    const u = h-i;
    const a = rows[Math.max(0,i-1)][component], b = rows[i][component];
    const c = rows[i+1][component], d = rows[Math.min(rows.length-1,i+2)][component];
    return b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)));
  }
  for (let j=0; j<=steps; j++) {
    const t = j/steps;
    const [a,b,c,d] = [0,1,2,3].map(k => sample(t,k));
    const angle = dye === undefined ? 0 : Math.atan2(
      sample(t+.001,0)-sample(t-.001,0), sample(t-.001,1)-sample(t+.001,1));
    const depth = dye === undefined ? 0 : sample(t,4);
    for (let i=0; i<sides; i++) {
      const sin = Math.sin(tau*i/sides), cos = Math.cos(tau*i/sides);
      if (dye === undefined) {
        const x = b*sin;
        const nose = .014*Math.exp(-((x/.046)**2+((a+.267)/.038)**2));
        positions.push(x,a,lerp(d,c,.5+.5*cos)+nose*Math.max(0,cos));
      } else {
        positions.push(a+sin*d*Math.cos(angle),b+sin*d*Math.sin(angle),c+cos*depth);
        strands.push(sin,t,dye);
      }
      if (j===0) continue;
      const l = j*sides+i, r = j*sides+(i+1)%sides;
      if (dye === undefined) indices.push(l-sides,r-sides,l,l,r-sides,r);
      else indices.push(l-sides,l,r-sides,l,r,r-sides);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  if (strands.length) geo.setAttribute('strand',new THREE.Float32BufferAttribute(strands,3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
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
  head.scale.setScalar(1.085);
  const sculpt = assembly(head, 'Porcelain and fringe');
  const bust = assembly(group, 'Shoulder mantle');
  const halo = assembly(group, 'Orbital dial');
  const dial = assembly(halo, 'Rotating dial');

  const initial = moods[initialMood];
  const glow = new THREE.MeshBasicMaterial({ color: initial.glow, toneMapped: false });
  const rim = new THREE.MeshBasicMaterial({ color: initial.rim, toneMapped: false });
  const core = new THREE.MeshBasicMaterial({ color: initial.core, toneMapped: false });
  const { skin, uniforms } = faceMaterial(glow.color,core.color,rim.color);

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
          float edge = pow(1. - clamp(dot(v,normal),0.,1.), 3.);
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
  const pearl = metal(0xfff8ff, .16, .38);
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

  const face: Section[] = [
    [-.591,0,.328,.328],[-.582,.092,.4,.203],[-.549,.193,.456,.042],
    [-.468,.346,.509,-.17],[-.353,.49,.545,-.29],[-.23,.564,.566,-.383],
    [-.077,.588,.579,-.428],[.103,.599,.572,-.461],[.28,.574,.526,-.46],
    [.483,.473,.42,-.385],[.613,.289,.277,-.234],[.673,0,.02,.02],
  ];
  mesh(sculpt,loft(face,72),skin);
  const hair = hairMaterial(rim.color,glow.color);
  const tails: THREE.Group[] = [], locks: THREE.Group[] = [], vanes: THREE.Group[] = [];
  function lock(parent: THREE.Group, rows: Lock[], dye = .18) {
    mesh(parent,loft(rows,16,dye),hair);
  }

  const cap = new THREE.SphereGeometry(1,48,36);
  cap.scale(.667,.789,.601);
  cap.translate(0,.017,-.114);
  const roots = new Float32Array(cap.attributes.position.count*3);
  cap.setAttribute('strand',new THREE.BufferAttribute(roots,3));
  mesh(sculpt,cap,hair);
  const mirror = (path: Point[]): Point[] => [...path, ...path.slice(1,-1).reverse().map(([x,y]):Point => [-x,y])];

  const band: [number,number,number][] = [
    [-.48,.496,.22],[-.276,.682,.251],[0,.712,.242],[.276,.682,.251],[.48,.496,.22],
  ];
  pipe(sculpt,basalt,band,.037);
  pipe(sculpt,pearl,band.map(([x,y,z])=>[x,y+.009,z+.013]),.031);
  pipe(sculpt,glow,band.map(([x,y,z])=>[x,y+.017,z+.042]),.008);

  for (const s of [-1,1]) {
    const side = assembly(sculpt,'Temple');
    side.scale.x = s;
    // Overlapping crown layers sweep away from the part and under the phones.
    lock(side,[[.025,.681,.016,.021,.024],[.244,.624,.157,.139,.125],
      [.476,.418,.163,.164,.155],[.535,.122,.12,.14,.153],
      [.548,-.25,.063,.093,.102],[.466,-.535,.113,.001,.002]],.38);
    lock(side,[[.048,.652,.118,.034,.024],[.327,.496,.348,.146,.129],
      [.476,.281,.347,.12,.134],[.550,.043,.297,.082,.123],
      [.532,-.255,.281,.054,.064],[.574,-.432,.311,.001,.001]],.55);
    lock(side,[[.449,.03,-.09,.105,.175],[.486,-.251,-.107,.136,.165],
      [.438,-.501,-.064,.135,.093],[.313,-.698,-.016,.001,.002]],.45);

    const fringe = assembly(head,'Temple curl');
    fringe.position.set(s*.518,.217,.379);
    fringe.scale.x = s;
    locks.push(fringe);
    lock(fringe,[[.009,.084,-.025,.057,.056],[.007,-.144,.039,.061,.082],
      [.009,-.369,.026,.063,.075],[-.011,-.569,.008,.063,.069],
      [-.05,-.704,.047,.049,.053],[-.126,-.781,.079,.001,.001]],1.02);
    lock(fringe,[[.044,-.159,-.028,.032,.048],[.058,-.424,-.019,.037,.064],
      [.063,-.62,.007,.043,.049],[.021,-.745,.019,.001,.002]],.75);

    // Root cuffs stay attached to the skull. The tails pivot behind them.
    const tail = assembly(head,'Ribboned twin tail');
    tail.position.set(s*.602,.318,-.21);
    tail.scale.x = s;
    tails.push(tail);
    lock(tail,[[.008,.014,-.013,.059,.084],[.18,.094,-.072,.156,.131],
      [.291,-.082,-.12,.155,.177],[.282,-.398,-.106,.142,.172],
      [.208,-.706,-.069,.115,.123],[.098,-.887,.002,.064,.065],
      [-.009,-1.003,.089,.002,.002]],1.04);
    lock(tail,[[.073,.009,.028,.077,.077],[.211,-.103,.019,.124,.121],
      [.212,-.349,.009,.098,.137],[.192,-.56,.047,.082,.095],
      [.107,-.74,.113,.055,.066],[.003,-.789,.183,.002,.002]],.92);
    lock(tail,[[.091,.052,-.12,.039,.053],[.271,-.03,-.19,.076,.086],
      [.371,-.293,-.162,.082,.09],[.399,-.539,-.128,.052,.07],
      [.313,-.742,-.075,.001,.001]],.73);

    lock(tail,[[.134,-.033,.024,.041,.032],[.301,-.157,.019,.059,.069],
      [.326,-.368,.013,.051,.062],[.29,-.599,.039,.048,.052],
      [.193,-.806,.068,.028,.041],[.082,-.881,.128,.001,.001]],.86);

    // Twin ribbon loops clasp the tails behind each ear.
    const cuff = assembly(side,'Ribbon clasp');
    cuff.position.set(.698,.319,.202);
    cuff.rotation.z = -.32;
    for (const direction of [-1,1]) {
      const loop = assembly(cuff,'Loop');
      loop.scale.y = direction;
      plate(loop,basalt,[[-.041,.01],[-.016,.138],[.077,.177],[.093,.081],[.03,.005]],.01,.095,.012);
      plate(loop,glow,[[-.03,.019],[-.007,.128],[.066,.157],[.077,.085],[.026,.011]],.024,.019,.006);
      plate(loop,pearl,[[.007,.032],[.026,.121],[.055,.131],[.048,.083]],.031,.011,.002);
    }
    mesh(cuff,new THREE.OctahedronGeometry(.071),core).position.z = .043;

    // Pearl ears sit in front of the crown so their lit insets stay visible.
    const ear = assembly(side,'Ear');
    ear.position.set(.47,.51,.291);
    ear.rotation.y = .25;
    const blade: Point[] = [[-.209,.029],[.078,.255],[.113,.256],
      [.151,.213],[.182,-.128],[.111,-.166]];
    plate(ear,basalt,blade,.068,.15,.018);
    plate(ear,pearl,blade,.092,.047,.009);
    plate(ear,steel,[[-.133,.027],[.085,.209],[.108,.193],[.137,-.072]],.107,.029,.007);
    plate(ear,glow,[[-.093,.029],[.074,.166],[.091,.155],[.11,-.042]],.12,.014,.004);
    plate(ear,core,[[-.034,.028],[.067,.117],[.076,.003]],.126,.009,.002);

    const pod = assembly(side,'Receiver');
    pod.position.set(.615,-.08,.128);
    pod.scale.setScalar(.88);
    pod.rotation.y = .57;
    const pad: Point[] = [[-.126,.111],[-.063,.19],[.081,.187],[.148,.093],
      [.14,-.086],[.062,-.179],[-.068,-.179],[-.141,-.103]];
    plate(pod,rubber,pad,.084,.217,.021);
    plate(pod,pearl,pad,.118,.102,.012);
    plate(pod,basalt,pad.map(([x,y]) => [x*.894,y*.88]),.135,.024,.007);
    arc(pod,steel,.112,.012).position.z = .14;
    arc(pod,rim,.089,.012,-2.3,4.6).position.z = .15;
    const driver = mesh(pod,new THREE.CylinderGeometry(.062,.069,.026,8),steel);
    driver.rotation.x = Math.PI/2;
    driver.position.z = .146;
    plate(pod,glow,[[0,.046],[.029,0],[0,-.046],[-.029,0]],.168,.014,.002);

    const bank = assembly(head, 'Radiator');
    bank.scale.x = s;
    bank.position.set(s*.604,.048,.24);
    vanes.push(bank);
    for (let j=0; j<3; j++) {
      const fin = assembly(bank,'Louver');
      fin.rotation.z = -.35*j;
      const len = .414 - j*.043;
      plate(fin,steel,[[-.052,0],[-.052,len*.69],[.032,len],[.051,len*.47],[.042,0]],
        .021,.079,.009);
      plate(fin,glow,[[-.039,.079],[-.033,len*.69],[.027,len*.956],[.026,len*.43],[.013,.079]],
        .034,.022,.003);
      plate(fin,core,[[-.013,.136],[-.009,len*.715],[.012,len*.84],[.009,.119]],.039,.012,.002);
    }
  }

  // Broad asymmetrical bangs, with a narrow forelock crossing the part.
  lock(sculpt,[[.137,.647,.069,.051,.034],[-.069,.571,.353,.129,.122],
    [-.282,.411,.437,.161,.117],[-.415,.207,.413,.092,.086],
    [-.497,-.038,.422,.002,.002]],.52);
  lock(sculpt,[[.113,.644,.067,.061,.036],[.038,.526,.439,.159,.122],
    [-.105,.394,.542,.113,.095],[-.274,.275,.506,.071,.069],
    [-.434,.074,.431,.002,.002]],.28);
  lock(sculpt,[[.111,.66,.071,.059,.035],[.255,.554,.369,.148,.135],
    [.326,.367,.463,.154,.133],[.401,.202,.434,.103,.106],
    [.48,.026,.388,.001,.001]],.38);
  lock(sculpt,[[.136,.629,.179,.042,.037],[.183,.439,.508,.096,.095],
    [.235,.323,.566,.079,.069],[.405,.152,.485,.002,.002]],.13);
  lock(sculpt,[[.146,.642,.155,.036,.029],[.103,.515,.497,.09,.107],
    [.043,.337,.564,.101,.102],[-.004,.203,.598,.067,.062],
    [.018,.05,.607,.001,.001]],.34);

  lock(sculpt,[[-.037,.566,.41,.017,.02],[-.109,.409,.595,.058,.063],
    [-.224,.299,.583,.051,.041],[-.31,.182,.528,.001,.001]],.14);
  lock(sculpt,[[.051,.475,.546,.028,.041],[.026,.32,.637,.038,.056],
    [-.055,.218,.622,.032,.033],[-.076,.098,.609,.001,.001]],.14);

  // Raised crescent clip with a floating four-point north star.
  const clip = assembly(sculpt,'Luna');
  clip.position.set(.315,.375,.614);
  clip.scale.setScalar(.8);
  clip.rotation.set(-.47,.49,.13);
  const moon = new THREE.Shape();
  moon.moveTo(.047,.139);
  moon.bezierCurveTo(-.159,.161,-.222,-.107,-.026,-.142);
  moon.bezierCurveTo(.054,-.154,.125,-.1,.138,-.044);
  moon.bezierCurveTo(-.018,-.117,-.102,.058,.047,.139);
  plate(clip,basalt,moon,.012,.034,.008);
  plate(clip,glow,moon,.032,.025,.005);
  plate(clip,core,[[.067,.112],[.085,.066],[.13,.048],[.085,.03],
    [.067,-.019],[.05,.03],[.003,.048],[.05,.066]],.041,.038,.002);

  // Four rounded corners of the manga anger mark stand proud of the bangs.
  const flare = assembly(head,'Temper');
  flare.position.set(-.338,.354,.654);
  const coral = new THREE.MeshBasicMaterial({ color: 0xff2b51, toneMapped: false });
  for (let i=0; i<4; i++) {
    const corner = assembly(flare,'Vein');
    corner.rotation.z = i*Math.PI/2;
    const bend: [number,number,number][] = [
      [.022,.122,0],[.03,.072,0],[.055,.04,0],[.115,.022,0],
    ];
    pipe(corner,pearl,bend,.026);
    pipe(corner,coral,bend.map(([x,y])=>[x,y,.016]),.019);
  }
  const boom: [number,number,number][] = [[-.673,-.155,.239],[-.648,-.291,.365],
    [-.505,-.414,.539],[-.334,-.438,.615],[-.236,-.422,.648]];
  pipe(sculpt,rubber,boom,.019);
  pipe(sculpt,alloy,boom.map(([x,y,z]) => [x,y+.005,z+.008]),.011);
  plate(sculpt,basalt,[[-.302,-.406],[-.205,-.389],[-.173,-.414],[-.182,-.444],
    [-.271,-.462],[-.303,-.447]],.686,.072,.009);
  plate(sculpt,glow,[[-.254,-.418],[-.202,-.41],[-.207,-.434],[-.253,-.44]],.694,.013,.003);

  // Floating neck seals and a pearl-trimmed bow around the lunar crystal.
  shell(bust,pearl,[[-.746,.218,.204,-.21],[-.549,.172,.176,-.16],[-.294,.16,.164,-.16]]);
  for (let i=0; i<3; i++) {
    const seal = arc(bust,i===1 ? glow : basalt,.179,.013);
    seal.rotation.x = Math.PI/2;
    seal.position.y = -.524 - i*.038;
  }
  const chest: Surface = (x,y) => .346 - .57*x*x - .78*(y+.71)**2;
  plate(bust,basalt,mirror([[0,-.69],[.26,-.574],[.514,-.619],[.69,-.824],
    [.44,-.957],[.224,-1.002],[0,-1.013]]),chest,.348,.023);
  for (const s of [-1,1]) {
    const side = assembly(bust,'Collar');
    side.scale.x = s;
    plate(side,pearl,[[.405,-.61],[.554,-.57],[.68,-.618],[.773,-.787],
      [.554,-.906],[.421,-.861]],(x,y)=>chest(x,y)+.029,.199,.031);
    plate(side,steel,[[.481,-.837],[.584,-.682],[.685,-.668],[.757,-.799],
      [.553,-.911]],(x,y)=>chest(x,y)+.061,.077,.014);
    plate(side,glow,[[.528,-.84],[.616,-.711],[.671,-.708],[.575,-.847]],
      (x,y)=>chest(x,y)+.081,.019,.007);
    plate(side,basalt,[[.058,-.666],[.296,-.486],[.38,-.513],[.369,-.684],
      [.163,-.801]],(x,y)=>chest(x,y)+.046,.24,.017);
    plate(side,pearl,[[.073,-.671],[.294,-.507],[.352,-.531],[.107,-.726]],
      (x,y)=>chest(x,y)+.069,.052,.008);
    plate(side,glow,[[.098,-.744],[.351,-.557],[.343,-.603],[.127,-.775]],
      (x,y)=>chest(x,y)+.069,.021,.002);

    const wing: Point[] = [[.051,-.744],[.258,-.667],[.303,-.697],[.29,-.87],
      [.235,-.893],[.05,-.823]];
    plate(side,alloy,wing,(x,y)=>chest(x,y)+.127,.127,.015);
    plate(side,basalt,wing,(x,y)=>chest(x,y)+.145,.055,.005);
    plate(side,rim,[[.101,-.777],[.257,-.713],[.259,-.755],[.127,-.793]],
      (x,y)=>chest(x,y)+.153,.014,.002);
    plate(side,pearl,[[.105,-.809],[.235,-.852],[.273,-.839],[.242,-.883]],
      (x,y)=>chest(x,y)+.156,.032,.003);
  }
  const kite: Point[] = [[0,-.621],[.141,-.774],[0,-.943],[-.141,-.774]];
  for (const [scale,mat,z] of [[1,pearl,.495],[.86,basalt,.51],[.71,glow,.526]] as const) {
    plate(bust,mat,kite.map(([x,y])=>[x*scale,(y+.776)*scale-.776]),z,.064,.007);
  }
  const charm = assembly(bust,'Moonstone');
  charm.position.set(0,-.775,.537);
  charm.scale.setScalar(.389);
  plate(charm,core,moon,.018,.024,.003);
  const reactor = new THREE.PointLight(initial.glow,.084,.84,1.6);
  reactor.position.set(0,-.552,.661);
  group.add(reactor);

  halo.position.set(0,.055,-.63);
  halo.scale.setScalar(1.258);
  arc(halo,steel,1.065,.011);
  arc(halo,rim,1.065,.008).position.z = .025;
  for (let i=0; i<3; i++) {
    const a = i*tau/3;
    arc(dial,glow,1.027,.006,a+.13,1.37);
    arc(dial,core,1.027,.01,a+1.57,.124);
  }
  const nodes = [0,1,2].map(i => {
    const satellite = assembly(dial,'Tensor node');
    const a = i*tau/3;
    satellite.position.set(1.046*Math.cos(a),1.046*Math.sin(a),.055);
    mesh(satellite,new THREE.OctahedronGeometry(.047),steel);
    mesh(satellite,new THREE.OctahedronGeometry(.035),core).position.z = .049;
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
      // Keep the dense spline surfaces indexed. Hardware mixes extrusions
      // with indexed primitives, so only that batch needs expansion.
      const indexed = obj.material === hair || obj.material === skin;
      const geo: THREE.BufferGeometry = !indexed && obj.geometry.index
        ? obj.geometry.toNonIndexed() : obj.geometry;
      if (geo !== obj.geometry) obj.geometry.dispose();
      geo.applyMatrix4(transform);
      geo.deleteAttribute('uv');
      // Baking a mirrored assembly reverses its triangle winding.
      if (transform.determinant() < 0) {
        const attributes = geo.index ? [geo.index] : Object.values(geo.attributes);
        for (const attribute of attributes) {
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
      if (list.length === 1) {
        mesh(root,list[0],mat);
      } else {
        mesh(root,mergeGeometries(list),mat);
        list.forEach(g => g.dispose());
      }
    });
  }
  batch(sculpt);
  batch(flare);
  for (const part of [...locks,...tails]) batch(part);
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
  aura(halo,rim.color,1.113,.44,true).position.z = .041;
  const corona = aura(head,glow.color,.19,.32);
  corona.position.set(.315,.375,.679);
  corona.rotation.set(-.47,.49,.13);
  aura(flare,coral.color,.213,.52).position.z = .041;
  const bloom = aura(group,glow.color,.216,.41);
  bloom.position.set(0,-.776,.56);
  const sparks = new THREE.InstancedMesh(new THREE.OctahedronGeometry(1),glow,12);
  const spark = new THREE.Object3D();
  // Instances move through the entire ring. Use a fixed bound for culling.
  sparks.boundingSphere = new THREE.Sphere(new THREE.Vector3(0,0,.37),1.12);
  halo.add(sparks);
  const targetColor = new THREE.Color();
  let level: number = initial.level, speed: number = initial.speed;
  let last: number | undefined, orbit = .54, breath = 0;
  let px = 0, py = 0;
  function update(elapsed: number, mood: CoachMood, pointer?: { x: number; y: number }) {
    const dt = last === undefined ? 0 : clamp(elapsed-last,0,.1);
    last = elapsed;
    const target = moods[mood];
    const ease = 1 - Math.exp(-dt*9);
    level = lerp(level,target.level,ease);
    speed = lerp(speed,target.speed,ease);
    glow.color.lerp(targetColor.setHex(target.glow),ease);
    core.color.lerp(targetColor.setHex(target.core),ease);
    rim.color.lerp(targetColor.setHex(target.rim),ease);
    px = lerp(px,clamp(pointer?.x ?? 0,-1,1),ease);
    py = lerp(py,clamp(pointer?.y ?? 0,-1,1),ease);
    orbit += dt*speed;
    breath += dt*(1.65+level*.63);
    const inhale = Math.sin(breath);
    const heat = smoothstep(level,2,3);
    const strike = smoothstep(level,1,2);
    const jitter = heat*.006*Math.sin(71*elapsed);
    const tilt = strike*(.07+.024*Math.sin(breath*1.7));
    head.position.set(jitter,.116+.012*inhale-.012*strike,.029*strike);
    head.rotation.set(.058*strike-.102*py+.016*inhale+jitter,
      .155*px+.026*Math.sin(.69*breath),tilt-.031*px+jitter);
    bust.position.y = .008*inhale;
    bust.rotation.y = px*.064;
    halo.rotation.set(.057+.025*Math.sin(orbit),-.083+.05*Math.cos(orbit),0);
    dial.rotation.z = -orbit;
    nodes.forEach((node,i) => { node.rotation.y = .52*Math.sin(orbit*3+i); });
    uniforms.tension.value = level;
    uniforms.gaze.value.set(.032*px,.023*py);
    uniforms.blink.value = 1 - smoothstep(Math.abs(elapsed%4.9-4.56),.019,.122);
    tails.forEach((tail,i) => {
      const sway = Math.sin(breath*.91+i*.63);
      // Tuck the near tail in as the head turns toward the edge of the badge.
      tail.rotation.z = (i ? 1 : -1)*(.077*sway-.019*strike)+head.rotation.y*.31;
      tail.position.y = .318+.022*Math.sin(breath*1.82+i*.63);
      tail.rotation.x = .084*Math.sin(breath+i*.48)-py*.06;
      locks[i].rotation.z = (i ? 1 : -1)*(.024*sway+.021*strike)-px*.036;
    });
    sparks.visible = heat>.02;
    if (sparks.visible) {
      for (let i=0; i<sparks.count; i++) {
        const t = (elapsed*1.33+i*.372)%1;
        const a = (i%2 ? 1 : -1)*(.64+(i%6)*.184+t*.18);
        const r = .892+.146*t;
        spark.position.set(r*Math.sin(a),r*Math.cos(a),.37);
        spark.rotation.z = -a-.35;
        spark.scale.set(.014,.059,.014).multiplyScalar(Math.sin(Math.PI*t)*heat);
        spark.updateMatrix();
        sparks.setMatrixAt(i,spark.matrix);
      }
      sparks.instanceMatrix.needsUpdate = true;
    }
    vanes.forEach((bank,i) => {
      bank.visible = heat > .015;
      bank.scale.y = .18 + heat*(.82+.036*Math.sin(elapsed*24+i));
      bank.rotation.z = (i===0 ? 1 : -1)*(.56+.18*heat+jitter);
    });
    flare.visible = heat > .04;
    flare.scale.setScalar(heat*(1+.074*Math.sin(elapsed*11)));
    flare.rotation.z = -.24+.069*Math.sin(elapsed*9);
    bloom.position.y = bust.position.y-.776;
    reactor.color.copy(glow.color);
    reactor.intensity = .052+.011*inhale+heat*(.108+.042*Math.sin(elapsed*33));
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
      uniforms.irisArt.value.dispose();
      sparks.dispose();
      reactor.dispose();
      group.clear();
    },
  };
}
