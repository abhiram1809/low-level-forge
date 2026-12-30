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
  calm:    { level: 0, glow: 0x16f9bc, rim: 0x29dafa, core: 0xcafff7, speed: 0.24 },
  strict:  { level: 1, glow: 0xffb30b, rim: 0xff6826, core: 0xfff2a6, speed: 0.54 },
  brutal:  { level: 2, glow: 0xff174d, rim: 0xde43ff, core: 0xffbd44, speed: 1.05 },
  furious: { level: 3, glow: 0xff2308, rim: 0xff600b, core: 0xffed75, speed: 1.82 },
};

type Point = [number, number];
type Surface = (x: number, y: number) => number;
const tau = 2 * Math.PI;
const { clamp, lerp, smoothstep } = THREE.MathUtils;

// Shade in head space so the eyelids, iris masks and cheek inlays all follow
// the actual surface. Pixel derivatives keep the line work legible in badges.
const portraitVertex = `
  varying vec3 local, viewNormal, toEye;
  #ifdef LUNA_HAIR
    attribute vec3 strand;
    varying vec3 fibre;
  #endif
  void main() {
    #ifdef LUNA_HAIR
      fibre = strand;
    #endif
    local = position;
    viewNormal = normalMatrix * normal;
    vec4 mv = modelViewMatrix * vec4(position, 1.);
    toEye = -mv.xyz;
    gl_Position = projectionMatrix * mv;
  }`;

function faceMaterial(glow: THREE.Color, core: THREE.Color, rim: THREE.Color) {
  return new THREE.ShaderMaterial({
    uniforms: {
      glow: { value: glow }, core: { value: core }, rim: { value: rim },
      gaze: { value: new THREE.Vector2() }, tension: { value: 0 }, blink: { value: 0 },
    },
    vertexShader: portraitVertex,
    fragmentShader: `
      varying vec3 local, viewNormal, toEye;
      uniform vec3 glow, core, rim;
      uniform vec2 gaze;
      uniform float tension, blink;
      float ink(float d) {
        float aa = max(.0008, fwidth(d)*.50);
        return 1. - smoothstep(-aa, aa, d);
      }
      float stroke(vec2 p, vec2 a, vec2 b, float radius) {
        vec2 ab = b-a;
        return ink(length(p-a-ab*clamp(dot(p-a,ab)/dot(ab,ab),0.,1.))-radius);
      }
      float blush(vec2 p) { return exp(-dot(p,p)); }
      void main() {
        vec3 n = normalize(viewNormal);
        vec2 p = vec2(abs(local.x), local.y);
        float edge = 1. - clamp(dot(n,normalize(toEye)),0.,1.);
        float light = dot(n,normalize(vec3(.45,.65,.77)));
        float shadow = smoothstep(.085,.33,p.y + .5*p.x*p.x);
        vec3 col = mix(vec3(.44,.33,.46),vec3(1.,.854,.79),smoothstep(-.56,.65,light));
        col *= 1.-.32*shadow;
        col += rim * pow(edge,3.) * .75;
        vec3 liner = vec3(.009,.005,.025);
        float focus = smoothstep(0.,1.,tension);
        float glare = smoothstep(1.,2.,tension);
        float heat = smoothstep(2.,3.,tension);

        // Blush under the ceramic, stylized nose shadow and cheek panel joints.
        col = mix(col,vec3(1.,.285,.345),.32*blush((p-vec2(.302,-.237))/vec2(.135,.063)));
        col *= 1.-.29*blush((p-vec2(0.,-.279))/vec2(.027,.013));
        col += .16*blush((p-vec2(.008,-.233))/vec2(.015,.028));
        float joint = max(stroke(p,vec2(.56,-.135),vec2(.347,-.282),.005),
                          stroke(p,vec2(.347,-.282),vec2(.277,-.49),.005));
        col = mix(col,vec3(.115,.096,.17),joint*.76);
        col = mix(col,liner,stroke(p,vec2(.357,-.254),vec2(.424,-.207),.019));
        col = mix(col,glow,stroke(p,vec2(.359,-.254),vec2(.413,-.216),.010));

        // Mirrored almond lids. Close both curves onto the same smiling arc.
        float x = (p.x-.231)/.168;
        float u = clamp(x,-1.,1.);
        float arc = sqrt(max(.0,1.-u*u));
        float small = smoothstep(.013,.05,fwidth(local.y));
        float tilt = .018+.025*focus+.042*glare+.014*heat;
        float top = -.062 + tilt*u + (.123-.051*focus-.012*glare+.023*heat)*arc;
        top += (.021+.014*focus)*smoothstep(.72,1.,u);
        float bottom = -.062 + tilt*u*(.62+.38*pow(abs(u),4.)) - (.109-.018*focus+.018*heat)*arc;
        float closed = -.092+.02*u-.034*arc;
        top = mix(top,closed,blink);
        bottom = mix(bottom,closed,blink);
        float eye = (1.-smoothstep(.84,1.,blink)) * ink(max(max(p.y-top,bottom-p.y),abs(p.x-.231)-.168));
        vec3 sclera = mix(vec3(.51,.49,.66),vec3(1.),smoothstep(0.,.066,top-p.y));

        vec2 q = (vec2(local.x-sign(local.x)*.22,p.y+.066)-gaze)
                 / (vec2(.112,.139)*(1.-.11*heat-.055*glare));
        float r = length(q);
        float band = smoothstep(-.54,.88,q.y);
        vec3 iris = mix(glow*1.18,glow*.037+liner,band);
        iris += core * .45 * smoothstep(.38,.83,-q.y);
        float radial = cos(26.*atan(q.y,q.x+.00001)+r*4.);
        iris += core * (.32+.13*radial) * smoothstep(.32,.81,r) * max(-q.y,0.);
        iris += glow * (1.-smoothstep(.01,.078,abs(r-.56))) * .56;
        iris = mix(iris,liner,ink(length(q*vec2(1.21,1.))-.465));
        iris = mix(iris,liner,ink(.845-r)*.93);
        iris *= .32+.68*smoothstep(.0,.081,top-p.y);
        iris += glow*(.15+.36*small)*smoothstep(.35,.65,r);
        float glint = ink(length(q-vec2(-.365,.34-.12*focus))-.203);
        glint = max(glint,ink(length(q-vec2(.39,-.46))-.107));
        glint = max(glint,ink(length(q-vec2(.16,.51))-.069));
        iris = mix(iris,vec3(1.),glint);
        col = mix(col,mix(sclera,iris,ink(r-1.)),eye);

        // Winged lashes, tapered lower lid, then independently articulated brows.
        float lash = .015+.018*arc+.009*u+.007*glare+.011*small;
        float upper = ink(max(abs(p.y-top-.35*lash)-lash*.67,abs(p.x-.231)-.168));
        vec2 wing = vec2(p.x-.386,p.y+.062-mix(tilt+.04,-.018,blink));
        float flick = ink(max(abs(wing.y-wing.x*.74-.004)-.027+.59*wing.x,
                              max(-wing.x-.012,wing.x-.047)));
        float lower = ink(max(abs(p.y-bottom)-.006-.003*u-.003*small,abs(p.x-.231)-.167));
        col = mix(col,liner,max(max(upper,flick),lower*.76));
        float browY = .126+.039*arc+.016*u - .029*focus-.028*glare-.017*heat
                    + (.037*focus+.058*glare+.02*heat)*u;
        float arch = clamp((p.x-.073)/.32,0.,1.);
        float weight = (.018+.006*glare+.005*small)*(1.26-arch*arch*1.16);
        weight *= .46+.54*smoothstep(0.,.14,arch);
        float brow = ink(max(abs(p.y-browY)-weight,abs(p.x-.233)-.16));
        col = mix(col,vec3(.042,.021,.059),brow);

        // From an asymmetric smile to a downturned lip and an open battle cry.
        float m = local.x/(.118-.019*focus+.034*heat);
        float curve = -.386+(.039-.043*focus-.026*glare)*m*m+.015*m*(1.-focus);
        curve += .004*abs(m)*(1.-glare);
        float gap = .088*heat*sqrt(max(0.,1.-m*m));
        float width = .011+.004*glare+.008*small-.008*pow(abs(m),4.);
        float lip = ink(max(abs(p.y-curve)-gap-width, (abs(m)-1.)*.118));
        vec3 mouth = mix(vec3(.069,.009,.034),vec3(.76,.106,.18),
                         smoothstep(.016,.07,curve-p.y));
        mouth = mix(mouth,vec3(1.,.93,.9),smoothstep(.48,.64,(p.y-curve)/max(.01,gap))*heat);
        col = mix(col,mouth,lip);
        gl_FragColor = vec4(col,1.);
        #include <colorspace_fragment>
      }`,
  });
}

// Each lock is a tapered, flattened tube. The two extra coordinates describe
// the cut across the lock and its distance from the root for dyed tips.
function hairMaterial(rim: THREE.Color, glow: THREE.Color) {
  return new THREE.ShaderMaterial({
    uniforms: { rim: { value: rim }, glow: { value: glow } },
    defines: { LUNA_HAIR: 1 },
    vertexShader: portraitVertex,
    fragmentShader: `
      varying vec3 local, viewNormal, toEye, fibre;
      uniform vec3 rim, glow;
      void main() {
        vec3 n = normalize(viewNormal);
        float edge = 1.-clamp(dot(n,normalize(toEye)),0.,1.);
        float light = dot(n,normalize(vec3(-.35,.68,.74)));
        float cut = fibre.x;
        float streak = abs(cut-.49);
        float sheen = abs(light-.89+.044*cos(cut*6.));
        vec3 col = mix(vec3(.003,.003,.019),vec3(.048,.051,.154),smoothstep(-.42,.97,light));
        col += vec3(.09,.1,.19) * (1.-smoothstep(.015,.088,sheen)) * smoothstep(.24,.58,n.z);
        col += vec3(.044,.039,.086) * (1.-smoothstep(.008,.09,abs(cut+.58)));
        float shine = abs(local.y-.399-.064*cut-.22*local.x*local.x);
        col += vec3(.103,.114,.219)*(1.-smoothstep(.009,.049,shine))
               * smoothstep(.3,.83,n.z) * smoothstep(.27,.51,local.z);
        col *= 1.-.56*smoothstep(.65,1.,abs(cut));
        col += rim * (.61*pow(edge,2.4) + .16*smoothstep(.84,.99,abs(cut)));
        float tip = smoothstep(.62,.975,fibre.y);
        float stripe = (1.-smoothstep(.052,.142,streak)) * smoothstep(.19,.66,fibre.y);
        col += mix(rim,glow,tip*.6) * fibre.z * (1.12*stripe + tip*(1.11+.41*cut));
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
        const nose = .062*Math.exp(-((x/.051)**2+((a+.238)/.066)**2))
                   + .024*Math.exp(-((x/.057)**2+((a+.135)/.118)**2));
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
  const sculpt = assembly(head, 'Porcelain and fringe');
  const bust = assembly(group, 'Shoulder mantle');
  const halo = assembly(group, 'Orbital dial');
  const dial = assembly(halo, 'Rotating dial');

  const initial = moods[initialMood];
  const glow = new THREE.MeshBasicMaterial({ color: initial.glow, toneMapped: false });
  const rim = new THREE.MeshBasicMaterial({ color: initial.rim, toneMapped: false });
  const core = new THREE.MeshBasicMaterial({ color: initial.core, toneMapped: false });
  const skin = faceMaterial(glow.color,core.color,rim.color);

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

  const face: Section[] = [
    [-.624,0,.315,.315],[-.61,.075,.388,.191],[-.561,.179,.444,.02],
    [-.463,.307,.482,-.17],[-.32,.449,.513,-.295],[-.158,.527,.547,-.399],
    [.015,.557,.558,-.432],[.253,.548,.522,-.442],[.455,.463,.422,-.363],
    [.571,.289,.277,-.234],[.637,0,.02,.02],
  ];
  mesh(sculpt,loft(face,72),skin);
  const hair = hairMaterial(rim.color,glow.color);
  const tails: THREE.Group[] = [], locks: THREE.Group[] = [], vanes: THREE.Group[] = [];
  function lock(parent: THREE.Group, rows: Lock[], dye = .18) {
    mesh(parent,loft(rows,16,dye),hair);
  }

  const cap = new THREE.SphereGeometry(1,48,36);
  cap.scale(.629,.726,.561);
  cap.translate(0,.018,-.096);
  const roots = new Float32Array(cap.attributes.position.count*3);
  cap.setAttribute('strand',new THREE.BufferAttribute(roots,3));
  mesh(sculpt,cap,hair);
  const mirror = (path: Point[]): Point[] => [...path, ...path.slice(1,-1).reverse().map(([x,y]):Point => [-x,y])];

  for (const s of [-1,1]) {
    const side = assembly(sculpt,'Temple');
    side.scale.x = s;
    // Overlapping crown layers sweep away from the part and under the phones.
    lock(side,[[.025,.681,.016,.021,.024],[.244,.624,.157,.139,.125],
      [.476,.418,.163,.164,.155],[.535,.122,.12,.14,.153],
      [.548,-.25,.063,.093,.102],[.466,-.535,.113,.001,.002]],.38);
    lock(side,[[.048,.652,.118,.034,.024],[.327,.496,.348,.146,.129],
      [.476,.281,.347,.12,.134],[.524,.043,.297,.082,.123],
      [.493,-.255,.281,.054,.064],[.574,-.432,.311,.001,.001]],.55);
    lock(side,[[.449,.03,-.09,.105,.175],[.486,-.251,-.107,.136,.165],
      [.438,-.501,-.064,.135,.093],[.313,-.698,-.016,.001,.002]],.45);

    const fringe = assembly(head,'Temple curl');
    fringe.position.set(s*.461,.217,.348);
    fringe.scale.x = s;
    locks.push(fringe);
    lock(fringe,[[.009,.084,-.025,.057,.056],[.007,-.144,.039,.061,.082],
      [.002,-.369,.026,.053,.075],[-.008,-.569,.008,.064,.069],
      [.019,-.751,.047,.056,.053],[.102,-.813,.079,.001,.001]],1.02);
    lock(fringe,[[.044,-.159,-.028,.032,.048],[.058,-.424,-.019,.037,.064],
      [.086,-.62,.007,.033,.049],[.164,-.718,.019,.001,.002]],.75);

    // Root cuffs stay attached to the skull. The tails pivot behind them.
    const tail = assembly(head,'Ribboned twin tail');
    tail.position.set(s*.543,.385,-.197);
    tail.scale.x = s;
    tails.push(tail);
    lock(tail,[[.008,.014,-.013,.059,.084],[.183,.11,-.072,.13,.131],
      [.324,-.065,-.12,.121,.177],[.324,-.389,-.106,.13,.172],
      [.318,-.687,-.069,.108,.123],[.221,-.902,.002,.062,.065],
      [.092,-.985,.089,.002,.002]],1.04);
    lock(tail,[[.073,.009,.028,.077,.077],[.212,-.089,.019,.122,.121],
      [.247,-.348,.009,.092,.137],[.266,-.544,.047,.076,.095],
      [.198,-.772,.113,.052,.066],[.107,-.823,.183,.002,.002]],.92);
    lock(tail,[[.091,.052,-.12,.039,.053],[.271,-.03,-.19,.071,.086],
      [.405,-.293,-.162,.084,.09],[.438,-.539,-.128,.053,.07],
      [.407,-.715,-.075,.001,.001]],.73);
    plate(side,basalt,[[.46,.439],[.574,.546],[.714,.39],[.63,.267]],-.012,.27,.015);
    plate(side,glow,[[.522,.467],[.549,.497],[.688,.348],[.664,.316]],.02,.038,.005);

    // Swept titanium ears with inset illuminated channels.
    const blade: Point[] = [[.433,.316],[.492,.566],[.665,.745],
      [.703,.716],[.659,.377],[.575,.229]];
    plate(side,basalt,blade,.147,.188,.013);
    plate(side,pearl,[[.458,.337],[.513,.559],[.664,.719],
      [.643,.45],[.571,.288]],.165,.046,.006);
    plate(side,steel,[[.504,.34],[.548,.545],[.647,.675],[.612,.431],[.571,.324]],.179,.028,.006);
    plate(side,rim,[[.53,.367],[.56,.532],[.627,.631],[.595,.445],[.566,.356]],.189,.013,.003);
    plate(side,core,[[.542,.389],[.571,.53],[.598,.566],[.573,.443]],.194,.009,.001);

    const pod = assembly(side,'Receiver');
    pod.position.set(.568,-.055,.112);
    pod.rotation.y = .69;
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
    bank.position.set(s*.589,.051,.071);
    vanes.push(bank);
    for (let j=0; j<3; j++) {
      const fin = assembly(bank,'Louver');
      fin.rotation.z = -.35*j;
      const len = .451 - j*.039;
      plate(fin,steel,[[-.052,0],[-.052,len*.69],[.032,len],[.051,len*.47],[.042,0]],
        .021,.079,.009);
      plate(fin,glow,[[-.039,.079],[-.033,len*.69],[.027,len*.956],[.026,len*.43],[.013,.079]],
        .034,.022,.003);
      plate(fin,core,[[-.013,.136],[-.009,len*.715],[.012,len*.84],[.009,.119]],.039,.012,.002);
    }
  }

  // Broad asymmetrical bangs, with a narrow forelock crossing the part.
  lock(sculpt,[[.137,.647,.069,.051,.034],[-.069,.572,.353,.144,.129],
    [-.282,.411,.437,.161,.117],[-.415,.207,.413,.092,.086],
    [-.497,-.038,.422,.002,.002]],.52);
  lock(sculpt,[[.113,.644,.067,.061,.036],[.038,.513,.439,.159,.116],
    [-.109,.344,.542,.126,.095],[-.274,.23,.506,.082,.069],
    [-.434,.074,.431,.002,.002]],.28);
  lock(sculpt,[[.111,.66,.071,.059,.035],[.255,.53,.369,.148,.135],
    [.326,.367,.463,.154,.133],[.401,.202,.434,.103,.106],
    [.48,.026,.388,.001,.001]],.38);
  lock(sculpt,[[.136,.629,.179,.042,.037],[.183,.439,.508,.096,.095],
    [.235,.297,.566,.079,.069],[.362,.145,.508,.002,.002]],.13);
  lock(sculpt,[[.146,.642,.155,.036,.029],[.103,.49,.503,.09,.107],
    [.043,.337,.564,.101,.102],[-.004,.203,.598,.067,.062],
    [.018,.05,.607,.001,.001]],.34);

  // Raised crescent clip with a floating four-point north star.
  const clip = assembly(sculpt,'Luna');
  clip.position.set(.293,.398,.605);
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

  const boom: [number,number,number][] = [[-.673,-.155,.239],[-.648,-.291,.365],
    [-.505,-.414,.539],[-.334,-.438,.615],[-.236,-.422,.648]];
  pipe(sculpt,rubber,boom,.019);
  pipe(sculpt,alloy,boom.map(([x,y,z]) => [x,y+.005,z+.008]),.011);
  plate(sculpt,basalt,[[-.302,-.406],[-.205,-.389],[-.173,-.414],[-.182,-.444],
    [-.271,-.462],[-.303,-.447]],.686,.072,.009);
  plate(sculpt,glow,[[-.254,-.418],[-.202,-.41],[-.207,-.434],[-.253,-.44]],.694,.013,.003);

  // Neck seals, articulated collar, swept shoulder shells and reactor.
  shell(bust,rubber,[[-.708,.217,.216,-.207],[-.536,.162,.158,-.159],[-.221,.159,.165,-.163]]);
  for (let i=0; i<3; i++) {
    const band = arc(bust,i===1 ? glow : steel,.164,.017);
    band.rotation.x = Math.PI/2;
    band.position.y = -.435 - i*.046;
  }
  const chest: Surface = (x,y) => .421 - .53*x*x - .68*(y+.645)**2;
  plate(bust,basalt,mirror([[0,-.614],[.439,-.37],[.683,-.452],[.709,-.687],
    [.464,-.848],[.214,-.94],[0,-.963]]),chest,.378,.024);
  for (const s of [-1,1]) {
    const side = assembly(bust,'Pauldron');
    side.scale.x = s;
    plate(side,steel,[[.197,-.55],[.341,-.374],[.422,-.342],[.532,-.452],
      [.488,-.592],[.147,-.776],[.061,-.662]],chest,.326,.021);
    plate(side,basalt,[[.11,-.642],[.354,-.424],[.411,-.384],[.432,-.421],
      [.419,-.502],[.163,-.695]],(x,y)=>chest(x,y)+.032,.199,.011);
    plate(side,rim,[[.154,-.647],[.365,-.476],[.402,-.429],[.39,-.501],[.18,-.682]],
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

  halo.position.set(0,.055,-.63);
  halo.scale.setScalar(1.145);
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
  aura(halo,rim.color,1.113,.44,true).position.z = .032;
  const corona = aura(head,glow.color,.244,.49);
  corona.position.set(.288,.398,.679);
  corona.rotation.set(-.47,.49,.13);
  const bloom = aura(group,glow.color,.216,.57);
  bloom.position.set(0,-.716,.56);
  const sparks = new THREE.InstancedMesh(new THREE.OctahedronGeometry(1),glow,12);
  const spark = new THREE.Object3D();
  // Instances move through the entire ring. Use a fixed bound for culling.
  sparks.boundingSphere = new THREE.Sphere(new THREE.Vector3(0,0,.37),1.12);
  halo.add(sparks);
  const targetColor = new THREE.Color();
  let level: number = initial.level, speed: number = initial.speed;
  let last: number | undefined, orbit = .54, breath = 0;
  let px = 0, py = 0;
  const uniforms = skin.uniforms;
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
    head.position.set(jitter,.194+.012*inhale-.012*strike,.029*strike);
    head.rotation.set(.058*strike-.102*py+.016*inhale+jitter,
      .179*px+.032*Math.sin(.69*breath),tilt-.031*px+jitter);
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
      tail.rotation.z = (i ? 1 : -1)*(.059*sway-.047*strike)-px*.05;
      tail.rotation.x = .066*Math.sin(breath+i*.48)-py*.06;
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
    bloom.position.y = bust.position.y-.716;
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
      sparks.dispose();
      reactor.dispose();
      group.clear();
    },
  };
}
