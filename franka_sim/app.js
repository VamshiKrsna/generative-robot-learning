import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.161.0/build/three.module.js';

const mount = document.querySelector('#viewport');
const scene = new THREE.Scene();
scene.background = new THREE.Color('#121719');
scene.fog = new THREE.Fog('#121719', 5.7, 10.5);
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 30);
camera.position.set(2.9, 2.55, 3.35);
camera.lookAt(0, 0.83, 0);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
mount.appendChild(renderer.domElement);

scene.add(new THREE.HemisphereLight(0xdce8e2, 0x333b38, 2.1));
const key = new THREE.DirectionalLight(0xfff8e9, 3.2);
key.position.set(2.4, 4.5, 3.2); key.castShadow = true; key.shadow.mapSize.set(1024, 1024); scene.add(key);
const fill = new THREE.DirectionalLight(0x90b4c2, 1.1); fill.position.set(-3, 2, -2); scene.add(fill);

const floor = new THREE.Mesh(new THREE.PlaneGeometry(12, 12), new THREE.MeshStandardMaterial({ color: '#171e20', roughness: .9 }));
floor.rotation.x = -Math.PI / 2; floor.position.y = -.012; floor.receiveShadow = true; scene.add(floor);
const grid = new THREE.GridHelper(4, 40, '#3a4845', '#27312f'); grid.position.y = .002; grid.material.transparent = true; grid.material.opacity = .48; scene.add(grid);
// A soft circular ground marker makes the fixed robot origin easy to read.
const originRing = new THREE.Mesh(new THREE.RingGeometry(.25, .258, 64), new THREE.MeshBasicMaterial({ color: '#718278', transparent: true, opacity: .55, side: THREE.DoubleSide }));
originRing.rotation.x = -Math.PI / 2; originRing.position.y = .006; scene.add(originRing);

const white = new THREE.MeshStandardMaterial({ color: '#e8ece7', roughness: .34, metalness: .08 });
const whiteShade = new THREE.MeshStandardMaterial({ color: '#cbd3ce', roughness: .42, metalness: .12 });
const charcoal = new THREE.MeshStandardMaterial({ color: '#424b49', roughness: .42, metalness: .28 });
const dark = new THREE.MeshStandardMaterial({ color: '#242c2a', roughness: .38, metalness: .3 });
const accent = new THREE.MeshStandardMaterial({ color: '#c6f05b', roughness: .38, emissive: '#40591d', emissiveIntensity: .3 });
const jointMats = [white, whiteShade, white, whiteShade, white, whiteShade, white];
const jointNames = ['J1','J2','J3','J4','J5','J6','J7'];
const axes = ['y','z','z','y','z','y','z'];
const limits = [[-166,166],[-101,101],[-166,166],[-176,-3],[-166,166],[-1,215],[-166,166]];
const initial = [0,-35,0,-115,0,80,45];
const values = [...initial];
const links = [.32,.30,.30,.27,.22,.14,.12];
const chain = [];
const robot = new THREE.Group(); scene.add(robot);

function cylinderBetween(parent, a, b, radius, material, radial=32) {
  const va = new THREE.Vector3(...a), vb = new THREE.Vector3(...b), d = new THREE.Vector3().subVectors(vb, va);
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, d.length(), radial), material);
  mesh.position.copy(va.add(vb).multiplyScalar(.5)); mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0), d.normalize()); mesh.castShadow=true; mesh.receiveShadow=true; parent.add(mesh); return mesh;
}
function sphere(parent, radius, material, pos=[0,0,0], scale=[1,1,1]) {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 24, 16), material); mesh.position.set(...pos); mesh.scale.set(...scale); mesh.castShadow=true; mesh.receiveShadow=true; parent.add(mesh); return mesh;
}
function box(parent, size, material, pos=[0,0,0], radius=.015) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material); mesh.position.set(...pos); mesh.castShadow=true; mesh.receiveShadow=true; parent.add(mesh); return mesh;
}

// Weighted plinth and rounded pedestal.
const base = new THREE.Mesh(new THREE.CylinderGeometry(.19,.205,.105,48), charcoal); base.position.y=.0525; base.castShadow=true; base.receiveShadow=true; robot.add(base);
const baseTop = new THREE.Mesh(new THREE.CylinderGeometry(.158,.17,.055,48), whiteShade); baseTop.position.y=.132; baseTop.castShadow=true; robot.add(baseTop);
const baseCollar = new THREE.Mesh(new THREE.CylinderGeometry(.108,.135,.12,32), white); baseCollar.position.set(0,.215,0); baseCollar.castShadow=true; robot.add(baseCollar);

let parent = robot;
for (let i=0; i<7; i++) {
  const pivot = new THREE.Group();
  if (i === 0) pivot.position.set(0,.28,0);
  else pivot.position.set(0,links[i-1],0);
  parent.add(pivot);
  const jr = i===0 ? .105 : (i===3 || i===5 ? .078 : .085);
  const jointBall = new THREE.Mesh(new THREE.SphereGeometry(jr, 28, 20), jointMats[i]); jointBall.castShadow=true; jointBall.receiveShadow=true; pivot.add(jointBall);
  const band = new THREE.Mesh(new THREE.TorusGeometry(jr*.91,.009,8,32), dark); band.rotation.x=Math.PI/2; pivot.add(band);
  // Slim joint ID stripe, also provides a dependable mouse hit target.
  const hit = new THREE.Mesh(new THREE.SphereGeometry(jr*1.48,16,12), new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:0,depthWrite:false}));
  hit.userData.jointIndex=i; hit.name=`joint-hit-${i}`; pivot.add(hit);
  if (i<6) {
    const L=links[i];
    let r = [0.067,0.061,0.056,0.052,0.044,0.037][i];
    const material=i%2===0?white:whiteShade;
    const body = new THREE.Mesh(new THREE.CylinderGeometry(r*.76,r,L,32),material);
    body.position.y=L/2; body.castShadow=true; body.receiveShadow=true; pivot.add(body);
    // Narrow graphite seams at the two ends give the arm its segmented industrial finish.
    const seam = new THREE.Mesh(new THREE.CylinderGeometry(r*.82,r*.88,.018,32),charcoal); seam.position.y=.025; pivot.add(seam);
    sphere(pivot,r*.8,[dark,accent,white,accent,white,dark][i],[0,L-.01,0],[1,.58,1]);
  }
  const axis = axes[i]; pivot.rotation[axis]=THREE.MathUtils.degToRad(initial[i]);
  chain.push({pivot, hit, axis}); parent=pivot;
}

// Wrist cap, tool flange, and two finger pads form a simple parallel gripper.
const flange = new THREE.Mesh(new THREE.CylinderGeometry(.064,.071,.046,32), charcoal); flange.position.y=.08; flange.castShadow=true; parent.add(flange);
const flangeFace = new THREE.Mesh(new THREE.CylinderGeometry(.052,.052,.018,32), whiteShade); flangeFace.position.y=.112; flangeFace.castShadow=true; parent.add(flangeFace);
const tool = new THREE.Group(); tool.position.set(0,.12,0); parent.add(tool);
box(tool,[.11,.075,.09],white,[0,.04,0],.02);
box(tool,[.09,.02,.075],charcoal,[0,.085,0],.01);
const fingers=[];
for (const side of [-1,1]) {
  const g=new THREE.Group(); g.position.set(side*.043,.093,0); tool.add(g);
  box(g,[.018,.105,.025],whiteShade,[0,.05,0],.006);
  box(g,[.019,.016,.034],dark,[0,.102,0],.004);
  box(g,[.008,.075,.021],charcoal,[side*.004,.05,0],.002);
  const fingerHit=new THREE.Mesh(new THREE.BoxGeometry(.055,.13,.07),new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:0,depthWrite:false}));
  fingerHit.position.set(0,.052,0); fingerHit.userData.gripper=true; g.add(fingerHit);
  fingers.push(g);
}

// World axes marker at the robot base.
const axesHelper=new THREE.AxesHelper(.23); axesHelper.position.set(.24,.012,0); scene.add(axesHelper);

const readoutHost=document.querySelector('#jointReadouts');
const readouts=[];
jointNames.forEach((name,i)=>{
  const row=document.createElement('div'); row.className='joint-readout';
  row.innerHTML=`<span>${name}</span><b>${initial[i]}°</b>`;
  readouts.push(row.querySelector('b'));readoutHost.append(row);
});

function setJoint(i,deg){
  values[i]=THREE.MathUtils.clamp(deg,...limits[i]);
  chain[i].pivot.rotation[chain[i].axis]=THREE.MathUtils.degToRad(values[i]);
  readouts[i].textContent=`${Math.round(values[i])}°`;
  updatePose();
}
function updatePose(){
  scene.updateMatrixWorld(true);
  const p=new THREE.Vector3(); tool.getWorldPosition(p);
  document.querySelector('#poseX').textContent=p.x.toFixed(3);
  document.querySelector('#poseY').textContent=p.z.toFixed(3);
  document.querySelector('#poseZ').textContent=p.y.toFixed(3);
}
let opening=80;
function setOpening(mm){opening=THREE.MathUtils.clamp(mm,0,80); fingers[0].position.x=-opening/2000; fingers[1].position.x=opening/2000; document.querySelector('#gripperReadout').textContent=`${Math.round(opening)} mm`;}

const raycaster=new THREE.Raycaster(), pointer=new THREE.Vector2(); let activeJoint=-1, activeGripper=false, lastX=0, dragDistance=0;
const canvas=renderer.domElement;
function pickJoint(event){
  const rect=canvas.getBoundingClientRect(); pointer.x=((event.clientX-rect.left)/rect.width)*2-1; pointer.y=-((event.clientY-rect.top)/rect.height)*2+1;
  raycaster.setFromCamera(pointer,camera);
  const targets=[...chain.map(c=>c.hit),...fingers.map(g=>g.children.find(c=>c.userData.gripper))];
  const hits=raycaster.intersectObjects(targets,false);
  return hits.length?hits[0].object:-1;
}
canvas.addEventListener('pointerdown',e=>{
  const target=pickJoint(e); if(target===-1)return;
  activeGripper=Boolean(target.userData.gripper); activeJoint=activeGripper?-1:target.userData.jointIndex;
  lastX=e.clientX;dragDistance=0; canvas.classList.add('dragging'); canvas.setPointerCapture(e.pointerId); e.preventDefault();
});
canvas.addEventListener('pointermove',e=>{
  if(activeJoint<0&&!activeGripper)return;
  const delta=e.clientX-lastX; lastX=e.clientX;
  dragDistance+=Math.abs(delta);
  if(activeGripper)setOpening(opening+delta*.8);else setJoint(activeJoint,values[activeJoint]+delta*.55);
});
function endDrag(){
  if(activeGripper&&dragDistance<4)setOpening(opening>40?0:80);
  activeJoint=-1;activeGripper=false;canvas.classList.remove('dragging');
}
canvas.addEventListener('pointerup',endDrag);canvas.addEventListener('pointercancel',endDrag);

document.querySelector('#resetButton').addEventListener('click',()=>{
  initial.forEach((v,i)=>setJoint(i,v)); setOpening(80);
  const toast=document.querySelector('#toast');toast.textContent='Robot pose reset';toast.classList.add('show');setTimeout(()=>toast.classList.remove('show'),1500);
});
document.querySelector('#helpButton').addEventListener('click',()=>{
  const toast=document.querySelector('#toast');toast.textContent='Drag any visible joint left or right to rotate it. Drag either finger to open and close the gripper.';toast.classList.add('show');setTimeout(()=>toast.classList.remove('show'),2600);
});

function resize(){const w=mount.clientWidth,h=mount.clientHeight; if(!w||!h)return;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false)}
new ResizeObserver(resize).observe(mount); resize(); updatePose();
function animate(){requestAnimationFrame(animate);renderer.render(scene,camera)} animate();
