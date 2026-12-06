import * as THREE from './vendor/three.module.js';

// The robot meshes below come from the manual app's Franka model. The policy
// page arranges those same parts at the live ManiSkill link positions.
export function createPolicyScene(mount, {onPlace, onHeightPreview, onMessage} = {}) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#121719');
  scene.fog = new THREE.Fog('#121719', 5.7, 10.5);
  const camera = new THREE.PerspectiveCamera(38, 1, .1, 30);
  camera.position.set(1.65, 1.46, 1.8);
  camera.lookAt(-.26, .36, 0);
  const renderer = new THREE.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  mount.appendChild(renderer.domElement);

  scene.add(new THREE.HemisphereLight(0xdce8e2, 0x333b38, 2.1));
  const key = new THREE.DirectionalLight(0xfff8e9, 3.2);
  key.position.set(2.4, 4.5, 3.2);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0x90b4c2, 1.1);
  fill.position.set(-3, 2, -2);
  scene.add(fill);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(12, 12), new THREE.MeshStandardMaterial({color:'#171e20',roughness:.9}));
  floor.rotation.x = -Math.PI/2;
  floor.position.y = -.012;
  floor.receiveShadow = true;
  scene.add(floor);
  const grid = new THREE.GridHelper(4, 40, '#3a4845', '#27312f');
  grid.position.y = .002;
  grid.material.transparent = true;
  grid.material.opacity = .48;
  scene.add(grid);
  const ring = new THREE.Mesh(new THREE.RingGeometry(.25,.258,64),new THREE.MeshBasicMaterial({color:'#718278',transparent:true,opacity:.55,side:THREE.DoubleSide}));
  ring.rotation.x = -Math.PI/2;
  ring.position.y = .006;
  scene.add(ring);
  // The square is the API's actual X/Y placement limit in world metres.
  const placementFill = new THREE.Mesh(
    new THREE.PlaneGeometry(.5,.5),
    new THREE.MeshBasicMaterial({color:'#a8d968',transparent:true,opacity:.035,depthWrite:false,side:THREE.DoubleSide})
  );
  placementFill.rotation.x = -Math.PI/2;
  placementFill.position.y = .004;
  scene.add(placementFill);
  const placementBorder = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-.25,.008,-.25),new THREE.Vector3(.25,.008,-.25),
      new THREE.Vector3(.25,.008,.25),new THREE.Vector3(-.25,.008,.25)
    ]),
    new THREE.LineBasicMaterial({color:'#b4de75',transparent:true,opacity:.65})
  );
  scene.add(placementBorder);
  const hoverMarker = new THREE.Mesh(
    new THREE.RingGeometry(.018,.023,32),
    new THREE.MeshBasicMaterial({color:'#d8ff9a',side:THREE.DoubleSide,depthTest:false})
  );
  hoverMarker.rotation.x = -Math.PI/2;
  hoverMarker.visible = false;
  scene.add(hoverMarker);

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


  const displayRobot = new THREE.Group();
  scene.add(displayRobot);
  const displayBase = new THREE.Group();
  displayRobot.add(displayBase);
  for (const child of robot.children) {
    if (child !== chain[0].pivot) displayBase.add(child.clone(true));
  }
  const joints = chain.map((part, i) => {
    const group = new THREE.Group();
    displayRobot.add(group);
    const sourceBody = part.pivot.children.find(child => child.isMesh && child.geometry.type === 'CylinderGeometry' && child.geometry.parameters.height > .05);
    const sourceDeco = part.pivot.children.find(child => child.isMesh && child.geometry.type === 'SphereGeometry' && child.position.y > .05);
    let body = null, deco = null;
    for (const child of part.pivot.children) {
      if (child === part.hit || child === chain[i+1]?.pivot || child === tool) continue;
      const clone = child.clone(true);
      group.add(clone);
      if (child === sourceBody) body = clone;
      if (child === sourceDeco) deco = clone;
    }
    if (!body) {
      body = new THREE.Mesh(new THREE.CylinderGeometry(.035,.04,1,24),white);
      body.castShadow = true;
      group.add(body);
    }
    return {group, body, deco, originalLength:sourceBody ? links[i] : 1};
  });
  const displayTool = tool.clone(true);
  displayTool.scale.y = .55;
  displayRobot.add(displayTool);
  const displayFingers = displayTool.children.filter(child => child.type === 'Group');
  scene.remove(robot);

  const cube = new THREE.Mesh(new THREE.BoxGeometry(.04,.04,.04),new THREE.MeshStandardMaterial({color:'#ed7b5f',roughness:.42,metalness:.08}));
  cube.castShadow = true;
  cube.receiveShadow = true;
  scene.add(cube);
  const goal = new THREE.Mesh(new THREE.BoxGeometry(.043,.043,.043),new THREE.MeshBasicMaterial({color:'#c6f05b',transparent:true,opacity:.28,depthWrite:false}));
  goal.add(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(.043,.043,.043)),new THREE.LineBasicMaterial({color:'#c6f05b'})));
  scene.add(goal);
  const goalFoot = new THREE.Mesh(
    new THREE.RingGeometry(.028,.032,32),
    new THREE.MeshBasicMaterial({color:'#c6f05b',side:THREE.DoubleSide,depthTest:false})
  );
  goalFoot.rotation.x = -Math.PI/2;
  scene.add(goalFoot);
  const goalGuide = new THREE.Mesh(
    new THREE.CylinderGeometry(.002,.002,1,8),
    new THREE.MeshBasicMaterial({color:'#c6f05b',transparent:true,opacity:.65,depthWrite:false})
  );
  scene.add(goalGuide);
  const goalHit = new THREE.Mesh(
    new THREE.SphereGeometry(.052,16,12),
    new THREE.MeshBasicMaterial({transparent:true,opacity:0,depthWrite:false})
  );
  scene.add(goalHit);
  displayRobot.visible = cube.visible = goal.visible = goalFoot.visible = goalGuide.visible = goalHit.visible = false;

  const point = p => new THREE.Vector3(p[0],p[2],p[1]);
  // ManiSkill uses Z up; Three.js uses Y up. Reflection also changes quaternion signs.
  const quaternion = q => new THREE.Quaternion(-q[1],-q[3],-q[2],q[0]);
  const up = new THREE.Vector3(0,1,0);
  let target = null, current = null;
  let previewGoal = null;
  const canvas = renderer.domElement;
  const coordinates = document.getElementById('sceneCoordinates');
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const groundPlane = new THREE.Plane(new THREE.Vector3(0,1,0),0);
  const orbitTarget = new THREE.Vector3(-.26,.36,0);
  const initialOffset = camera.position.clone().sub(orbitTarget);
  const initialRadius = initialOffset.length();
  const initialAzimuth = Math.atan2(initialOffset.x,initialOffset.z);
  const initialPolar = Math.acos(initialOffset.y/initialRadius);
  let radius=initialRadius, azimuth=initialAzimuth, polar=initialPolar;
  let drag=null, hovering=false, placingBusy=false;

  function showCoordinates(position, label='TARGET') {
    if (!coordinates || !position) return;
    coordinates.textContent = `${label}  X ${position.x.toFixed(3)} · Y ${position.z.toFixed(3)} · Z ${position.y.toFixed(3)} m`;
  }
  function updateCamera() {
    camera.position.set(
      orbitTarget.x + radius*Math.sin(polar)*Math.sin(azimuth),
      orbitTarget.y + radius*Math.cos(polar),
      orbitTarget.z + radius*Math.sin(polar)*Math.cos(azimuth)
    );
    camera.lookAt(orbitTarget);
  }
  function resetView() {
    orbitTarget.set(-.26,.36,0);
    radius=initialRadius; azimuth=initialAzimuth; polar=initialPolar;
    updateCamera();
  }
  function setRay(event) {
    const rect=canvas.getBoundingClientRect();
    pointer.set(
      (event.clientX-rect.left)/rect.width*2-1,
      -(event.clientY-rect.top)/rect.height*2+1
    );
    raycaster.setFromCamera(pointer,camera);
  }
  function floorPoint(event) {
    setRay(event);
    return raycaster.ray.intersectPlane(groundPlane,new THREE.Vector3());
  }
  function insidePlacementArea(p) {
    return p && Math.abs(p.x)<=.25 && Math.abs(p.z)<=.25;
  }
  async function commitGoal(position) {
    if (!onPlace || placingBusy) return;
    placingBusy=true;
    previewGoal=position.clone();
    showCoordinates(previewGoal,'PLACING');
    try {
      await onPlace({x:Number(position.x.toFixed(3)),y:Number(position.z.toFixed(3)),z:Number(position.y.toFixed(3))});
    } catch (error) {
      onMessage?.(error.message);
      if (target) onHeightPreview?.(target.goal.y);
    } finally {
      previewGoal=null;
      placingBusy=false;
    }
  }
  function updateHover(event) {
    if (!target) return;
    setRay(event);
    const onGoal=raycaster.intersectObject(goalHit).length>0;
    const first=raycaster.intersectObjects([displayRobot,cube,floor],true)[0];
    const p=!onGoal && first?.object===floor ? floorPoint(event) : null;
    hovering=Boolean(onGoal||insidePlacementArea(p));
    hoverMarker.visible=Boolean(insidePlacementArea(p));
    if (hoverMarker.visible) {
      hoverMarker.position.set(p.x,.012,p.z);
      showCoordinates(new THREE.Vector3(p.x,target.goal.y,p.z),'PLACE');
    } else {
      showCoordinates(target.goal,onGoal?'DRAG HEIGHT':'TARGET');
    }
    canvas.classList.toggle('placing',hoverMarker.visible);
    canvas.classList.toggle('height-drag',onGoal);
  }
  canvas.addEventListener('pointerdown',event=>{
    if (event.button!==0 && event.button!==2) return;
    event.preventDefault();
    setRay(event);
    const height=event.button===0 && target && raycaster.intersectObject(goalHit).length>0;
    const first=raycaster.intersectObjects([displayRobot,cube,floor],true)[0];
    drag={
      mode:height?'height':(event.button===2||event.shiftKey?'pan':'orbit'),
      floorClick:!height && first?.object===floor,
      startX:event.clientX,startY:event.clientY,lastX:event.clientX,lastY:event.clientY,moved:false,
      heightOffset:0
    };
    if (height) {
      previewGoal=target.goal.clone();
      const normal=camera.position.clone().sub(previewGoal).setY(0);
      if (normal.lengthSq()<1e-8) normal.set(0,0,1);
      normal.normalize();
      drag.heightPlane=new THREE.Plane().setFromNormalAndCoplanarPoint(normal,previewGoal);
      const hit=raycaster.ray.intersectPlane(drag.heightPlane,new THREE.Vector3());
      drag.heightOffset=hit ? previewGoal.y-hit.y : 0;
    }
    hoverMarker.visible=false;
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove',event=>{
    if (!drag) { updateHover(event); return; }
    const dx=event.clientX-drag.lastX, dy=event.clientY-drag.lastY;
    drag.lastX=event.clientX; drag.lastY=event.clientY;
    if (Math.hypot(event.clientX-drag.startX,event.clientY-drag.startY)>4) drag.moved=true;
    if (drag.mode==='height') {
      setRay(event);
      const hit=raycaster.ray.intersectPlane(drag.heightPlane,new THREE.Vector3());
      if (hit) {
        previewGoal.y=THREE.MathUtils.clamp(hit.y+drag.heightOffset,.02,.45);
        showCoordinates(previewGoal,'HEIGHT');
        onHeightPreview?.(previewGoal.y);
      }
      return;
    }
    if (!drag.moved) return;
    if (drag.mode==='pan') {
      const right=new THREE.Vector3(1,0,0).applyQuaternion(camera.quaternion);
      const screenUp=new THREE.Vector3(0,1,0).applyQuaternion(camera.quaternion);
      orbitTarget.addScaledVector(right,-dx*radius*.0016);
      orbitTarget.addScaledVector(screenUp,dy*radius*.0016);
    } else {
      azimuth-=dx*.006;
      polar=THREE.MathUtils.clamp(polar+dy*.006,.12,Math.PI/2-.04);
    }
    updateCamera();
    canvas.classList.add('orbiting');
  });
  canvas.addEventListener('pointerup',event=>{
    if (!drag) return;
    const finished=drag; drag=null;
    canvas.releasePointerCapture(event.pointerId);
    canvas.classList.remove('orbiting','height-drag');
    if (finished.mode==='height') {
      if (finished.moved && previewGoal) void commitGoal(previewGoal.clone());
      else {previewGoal=null;onHeightPreview?.(target.goal.y);}
    } else if (finished.mode==='orbit' && !finished.moved && finished.floorClick && target) {
      const p=floorPoint(event);
      if (insidePlacementArea(p)) void commitGoal(new THREE.Vector3(p.x,previewGoal?.y??target.goal.y,p.z));
      else onMessage?.('Click inside the green placement square.');
    }
    updateHover(event);
  });
  canvas.addEventListener('pointercancel',()=>{drag=null;previewGoal=null;hoverMarker.visible=false;if(target)onHeightPreview?.(target.goal.y);canvas.classList.remove('orbiting','height-drag','placing');});
  canvas.addEventListener('pointerleave',()=>{if (!drag) {hovering=false;hoverMarker.visible=false;canvas.classList.remove('placing','height-drag');showCoordinates(target?.goal)}});
  canvas.addEventListener('contextmenu',event=>event.preventDefault());
  canvas.addEventListener('wheel',event=>{
    event.preventDefault();
    radius=THREE.MathUtils.clamp(radius*Math.exp(event.deltaY*.001),.55,5.5);
    updateCamera();
  },{passive:false});

  function update(status) {
    const L = status.links;
    if (!L?.panda_link0 || !L?.panda_hand || !L?.panda_leftfinger || !L?.panda_rightfinger || !status.cube_pose || !status.qpos) {
      throw new Error('Policy server did not provide the robot pose');
    }
    target = {
      base:point(L.panda_link0.p),
      joints:Array.from({length:7},(_,i)=>point(L[`panda_link${i+1}`].p)),
      hand:point(L.panda_hand.p),
      left:point(L.panda_leftfinger.p),
      right:point(L.panda_rightfinger.p),
      tcp:point(status.tcp),
      cube:point(status.cube_pose.p),
      cubeRotation:quaternion(status.cube_pose.q),
      goal:point(status.goal),
      opening:(status.qpos[7]+status.qpos[8])*1000
    };
    if (!current) {
      current = {...target, joints:target.joints.map(p=>p.clone())};
      for (const key of ['base','hand','left','right','tcp','cube','goal']) current[key] = target[key].clone();
      current.cubeRotation = target.cubeRotation.clone();
    }
    displayRobot.visible = cube.visible = goal.visible = goalFoot.visible = goalGuide.visible = goalHit.visible = true;
    if (!hovering && !drag && !previewGoal) showCoordinates(target.goal);
  }

  function snap() { current = null; }
  function previewHeight(height) {
    if (!target || !Number.isFinite(height)) return;
    previewGoal=target.goal.clone();
    previewGoal.y=THREE.MathUtils.clamp(height,.02,.45);
    showCoordinates(previewGoal,'HEIGHT');
  }
  function clearPreview() { previewGoal=null; }

  function animate() {
    requestAnimationFrame(animate);
    if (target && current) {
      const alpha = .22;
      for (const key of ['base','hand','left','right','tcp','cube','goal']) current[key].lerp(target[key],alpha);
      current.joints.forEach((p,i)=>p.lerp(target.joints[i],alpha));
      current.cubeRotation.slerp(target.cubeRotation,alpha);
      current.opening += (target.opening-current.opening)*alpha;
      displayBase.position.copy(current.base);
      for (let i=0;i<7;i++) {
        const joint=joints[i], start=current.joints[i], end=current.joints[i+1]||current.hand;
        const delta=end.clone().sub(start), length=delta.length();
        joint.group.position.copy(start);
        if (length>1e-5) joint.group.quaternion.setFromUnitVectors(up,delta.normalize());
        joint.body.position.y = length/2;
        joint.body.scale.y = length/joint.originalLength;
        if (joint.deco) joint.deco.position.y = Math.max(0,length-.01);
      }
      const xAxis=current.right.clone().sub(current.left).normalize();
      const yAxis=current.tcp.clone().sub(current.hand).normalize();
      const zAxis=xAxis.clone().cross(yAxis).normalize();
      yAxis.copy(zAxis).cross(xAxis).normalize();
      displayTool.position.copy(current.hand);
      displayTool.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAxis,yAxis,zAxis));
      if (displayFingers.length===2) {
        displayFingers[0].position.x = -current.opening/2000;
        displayFingers[1].position.x = current.opening/2000;
      }
      cube.position.copy(current.cube);
      cube.quaternion.copy(current.cubeRotation);
      const shownGoal=previewGoal||current.goal;
      goal.position.copy(shownGoal);
      goalHit.position.copy(shownGoal);
      goalFoot.position.set(shownGoal.x,.011,shownGoal.z);
      goalGuide.position.set(shownGoal.x,shownGoal.y/2,shownGoal.z);
      goalGuide.scale.y=shownGoal.y;
    }
    renderer.render(scene,camera);
  }
  new ResizeObserver(() => {
    const width=mount.clientWidth, height=mount.clientHeight;
    if (width && height) {
      camera.aspect=width/height;
      camera.updateProjectionMatrix();
      renderer.setSize(width,height,false);
    }
  }).observe(mount);
  animate();
  return {update,snap,resetView,previewHeight,clearPreview};
}
