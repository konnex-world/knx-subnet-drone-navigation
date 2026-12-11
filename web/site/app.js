/* Konnex Drone Planner subnet - public site. No build step. three.js 0.147 from CDN. */
(function(){
"use strict";

// ------------------------------------------------------------------ config
const QS=new URLSearchParams(location.search);
const API=(QS.get('api')||'https://testnet-rpc2.konnex.world:30443/planner/api').replace(/\/+$/,'');
const CHAIN_ENDPOINT='ws://2.31.21.153:9945';
const NETUID=null; // set when the subnet gets registered; the live API value (summary.validator.netuid) overrides it
const REPO_URL='https://github.com/konnex-world/knx-subnet-drone-navigation/tree/planner-subnet';
const REFRESH_MS=60000;
const MINER_COLORS=['#36d6ff','#ff5fa2','#ffd166','#4ade80','#b78bff','#ff9f43','#5eead4','#f87171'];
const COLOR_HEX={red:'#c0584a',blue:'#5f86b5',white:'#ecebe6',gray:'#9a9fa6',green:'#6aa06b',yellow:'#e2c25a',black:'#3a3f47',brown:'#8a6246'};

const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fx=(v,n)=>(v==null||isNaN(v))?'-':Number(v).toFixed(n==null?2:n);

// ------------------------------------------------------------------ api (with offline demo fallback)
let demo=QS.has('demo');
async function fetchJSON(url,ms){
 const ac=new AbortController(),t=setTimeout(()=>ac.abort(),ms||15000);
 try{const r=await fetch(url,{signal:ac.signal});if(!r.ok)throw new Error('HTTP '+r.status);return await r.json()}
 finally{clearTimeout(t)}}
function demoUrl(path){
 let m;
 if(path.startsWith('/summary'))return 'demo/summary.json';
 if(path.startsWith('/rounds?')||path==='/rounds')return 'demo/rounds.json';
 if((m=path.match(/^\/rounds\/(.+)$/)))return 'demo/round-'+m[1]+'.json';
 if(path==='/districts')return 'demo/districts.json';
 if((m=path.match(/^\/districts\/(.+)$/)))return 'demo/district-'+m[1]+'.json';
 return 'demo/none.json'}
const api=path=>demo?fetchJSON(demoUrl(path)):fetchJSON(API+path);

// ------------------------------------------------------------------ small helpers
function ago(iso){if(!iso)return '-';const s=Math.max(0,(Date.now()-Date.parse(iso))/1000);
 if(s<90)return Math.round(s)+' s ago';if(s<5400)return Math.round(s/60)+' min ago';if(s<172800)return (s/3600).toFixed(s<36000?1:0)+' h ago';return Math.round(s/86400)+' d ago'}
function absTime(iso){const d=new Date(iso);return isNaN(d)?'':d.toISOString().replace('T',' ').slice(0,16)+' UTC'}
const scCls=v=>v>=.75?'sc-hi':(v>.3?'sc-mid':'sc-lo');
const cap=s=>s?s[0].toUpperCase()+s.slice(1):s;
const short=h=>h&&h.length>16?h.slice(0,6)+'...'+h.slice(-5):h;
const minerName=m=>m.name||('uid '+m.uid);
function compass(wx,wy){const names=['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW'];
 const b=(Math.atan2(wx,wy)*180/Math.PI+360)%360;return names[Math.round(b/22.5)%16]}

// ------------------------------------------------------------------ three.js renderer / scene
const view=$('view');
const renderer=new THREE.WebGLRenderer({antialias:true,powerPreference:'high-performance'});
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.75));
renderer.outputEncoding=THREE.sRGBEncoding;
renderer.toneMapping=THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled=true;
renderer.shadowMap.type=THREE.PCFSoftShadowMap;
view.prepend(renderer.domElement);
renderer.domElement.setAttribute('role','img');
renderer.domElement.setAttribute('aria-label','3D view of the selected round: buildings, no-fly zones and the flight tracks of all miners');
const scene=new THREE.Scene();
const cam=new THREE.PerspectiveCamera(38,1,2,6000);
const ctr=new THREE.OrbitControls(cam,renderer.domElement);
ctr.enableDamping=true;ctr.dampingFactor=.08;ctr.maxPolarAngle=Math.PI*0.47;ctr.minDistance=30;ctr.maxDistance=2200;ctr.screenSpacePanning=false;
const lin=h=>new THREE.Color(h).convertSRGBToLinear();
const P=(x,y,z)=>new THREE.Vector3(x,z,-y); // sim frame (x east, y north, z up) -> three.js (y up)

const SKY={day:{top:'#3f7fd0',mid:'#9cc6ef',hor:'#e9eef0',fog:'#cfdeea',sun:'#fff3e0',sunI:2.7,hemi:.5,dir:[-.55,.62,.55],exp:.95},
           dusk:{top:'#2b3f73',mid:'#c48a7a',hor:'#ffc58a',fog:'#e7b796',sun:'#ffb070',sunI:2.4,hemi:.42,dir:[-.75,.24,.42],exp:1.05}};
const skyMat=new THREE.ShaderMaterial({side:THREE.BackSide,depthWrite:false,fog:false,
 uniforms:{top:{value:lin('#3f7fd0')},mid:{value:lin('#9cc6ef')},hor:{value:lin('#e9eef0')},sunDir:{value:new THREE.Vector3(-.5,.6,.5).normalize()},sunCol:{value:lin('#fff3e0')}},
 vertexShader:'varying vec3 vD;void main(){vD=normalize(position);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_Position.z=gl_Position.w;}',
 fragmentShader:'uniform vec3 top,mid,hor,sunDir,sunCol;varying vec3 vD;void main(){float h=vD.y;vec3 c=h>0.?mix(mix(hor,mid,smoothstep(0.,.18,h)),top,smoothstep(.18,.9,h)):hor*mix(1.,.8,smoothstep(0.,-.3,h));float s=max(dot(vD,sunDir),0.);c+=sunCol*(pow(s,600.)*6.+pow(s,12.)*.25);gl_FragColor=vec4(c,1.);}'});
const sky=new THREE.Mesh(new THREE.SphereGeometry(4000,32,16),skyMat);sky.frustumCulled=false;scene.add(sky);
scene.fog=new THREE.Fog(0xcfdeea,1500,5200);
const hemi=new THREE.HemisphereLight(0xdfefff,0x8a7f70,.6);scene.add(hemi);
const sun=new THREE.DirectionalLight(0xffffff,2.4);
sun.castShadow=true;sun.shadow.mapSize.set(2048,2048);
Object.assign(sun.shadow.camera,{left:-320,right:320,top:320,bottom:-320,near:10,far:2600});
sun.shadow.bias=-0.0006;sun.shadow.normalBias=0.7;
scene.add(sun);scene.add(sun.target);
const pmrem=new THREE.PMREMGenerator(renderer);
let envRT=null,skyMode='day';
function setSky(mode){
 skyMode=mode;const s=SKY[mode];
 skyMat.uniforms.top.value=lin(s.top);skyMat.uniforms.mid.value=lin(s.mid);skyMat.uniforms.hor.value=lin(s.hor);
 const d=new THREE.Vector3(...s.dir).normalize();skyMat.uniforms.sunDir.value.copy(d);skyMat.uniforms.sunCol.value=lin(s.sun);
 scene.fog.color=lin(s.fog);sun.color=lin(s.sun);sun.intensity=s.sunI;hemi.intensity=s.hemi;
 sun.position.copy(d.clone().multiplyScalar(1300));sun.target.position.set(0,0,0);
 renderer.toneMappingExposure=s.exp;
 const es=new THREE.Scene();es.add(new THREE.Mesh(sky.geometry,skyMat));
 if(envRT)envRT.dispose();envRT=pmrem.fromScene(es,0.02,1,5000);scene.environment=envRT.texture}

// ------------------------------------------------------------------ procedural textures
function rng(seed){let s=seed>>>0||1;return()=>{s^=s<<13;s>>>=0;s^=s>>17;s^=s<<5;s>>>=0;return s/4294967296}}
function hashStr(t){let h=2166136261;for(let i=0;i<t.length;i++){h^=t.charCodeAt(i);h=Math.imul(h,16777619)}return h>>>0}
function canvasTex(w,h,draw,rx,ry){const c=document.createElement('canvas');c.width=w;c.height=h;draw(c.getContext('2d'),w,h);
 const t=new THREE.CanvasTexture(c);t.wrapS=t.wrapT=THREE.RepeatWrapping;t.repeat.set(rx,ry);t.encoding=THREE.sRGBEncoding;t.anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());return t}
const texPunched=canvasTex(512,512,(g,w,h)=>{const r=rng(7);g.fillStyle='#f2efe9';g.fillRect(0,0,w,h);
 for(let i=0;i<4;i++)for(let j=0;j<4;j++){const x=i*128,y=j*128;
  g.fillStyle='#e0dcd4';g.fillRect(x,y+118,128,10);
  const v=r();const glass=v<.12?'#e9d9a8':(v<.5?'#3d4a5a':'#56677a');
  g.fillStyle='#c9c4bb';g.fillRect(x+30,y+26,68,78);
  const gr=g.createLinearGradient(0,y+28,0,y+102);gr.addColorStop(0,glass);gr.addColorStop(1,v<.12?'#cdb57a':'#2b3540');g.fillStyle=gr;g.fillRect(x+33,y+29,62,72);
  g.fillStyle='rgba(255,255,255,.18)';g.fillRect(x+63,y+29,3,72);g.fillRect(x+33,y+58,62,3)}},1/16,1/12.8);
const texGlass=canvasTex(512,512,(g,w,h)=>{const r=rng(11);
 const gr=g.createLinearGradient(0,0,w,h);gr.addColorStop(0,'#8fa3b8');gr.addColorStop(.5,'#5d7189');gr.addColorStop(1,'#7f94aa');g.fillStyle=gr;g.fillRect(0,0,w,h);
 for(let i=0;i<4;i++)for(let j=0;j<4;j++){const v=r();g.fillStyle=`rgba(${v<.2?'255,240,200':'200,225,255'},${(v*.22).toFixed(3)})`;g.fillRect(i*128+4,j*128+4,120,114)}
 g.fillStyle='#c5ccd4';for(let i=0;i<=4;i++)g.fillRect(i*128-3,0,6,h);for(let j=0;j<=4;j++)g.fillRect(0,j*128-7,w,12)},1/12,1/14.4);
const texPlain=canvasTex(256,128,(g,w,h)=>{g.fillStyle='#e7e4de';g.fillRect(0,0,w,h);g.fillStyle='#d6d2ca';for(let y=0;y<h;y+=8)g.fillRect(0,y,w,2);
 g.fillStyle='#4a5664';for(let i=0;i<4;i++)g.fillRect(i*64+12,40,40,22)},1/16,1/8);
const texStone=canvasTex(256,256,(g,w,h)=>{const r=rng(5);g.fillStyle='#ece4d4';g.fillRect(0,0,w,h);
 for(let y=0;y<h;y+=16)for(let x=(y/16)%2*16;x<w;x+=32){const v=228+r()*20|0;g.fillStyle=`rgb(${v},${v-6},${v-18})`;g.fillRect(x+1,y+1,30,14)}
 for(let i=0;i<3;i++){g.fillStyle='#46515c';g.fillRect(i*85+28,60,28,120);g.beginPath();g.arc(i*85+42,60,14,Math.PI,0);g.fill()}},1/12,1/12);
const texHeli=(()=>{const c=document.createElement('canvas');c.width=c.height=256;const g=c.getContext('2d');
 g.fillStyle='#2d3440';g.beginPath();g.arc(128,128,124,0,7);g.fill();g.strokeStyle='#ffd166';g.lineWidth=10;g.beginPath();g.arc(128,128,104,0,7);g.stroke();
 g.fillStyle='#fff';g.font='bold 140px Segoe UI,Arial';g.textAlign='center';g.textBaseline='middle';g.fillText('H',128,136);
 const t=new THREE.CanvasTexture(c);t.encoding=THREE.sRGBEncoding;return t})();
function aoPatch(m,lo){m.onBeforeCompile=sh=>{
 sh.vertexShader=sh.vertexShader.replace('#include <common>','#include <common>\nvarying float vWY;').replace('#include <begin_vertex>','#include <begin_vertex>\nvWY=(modelMatrix*vec4(transformed,1.0)).y;');
 sh.fragmentShader=sh.fragmentShader.replace('#include <common>','#include <common>\nvarying float vWY;').replace('#include <dithering_fragment>','#include <dithering_fragment>\ngl_FragColor.rgb*=mix('+lo.toFixed(2)+',1.0,smoothstep(0.0,16.0,vWY));')};return m}
const MAT={
 punched:aoPatch(new THREE.MeshStandardMaterial({map:texPunched,vertexColors:true,roughness:.82,metalness:0,envMapIntensity:.6}),.5),
 glass:aoPatch(new THREE.MeshStandardMaterial({map:texGlass,vertexColors:true,roughness:.18,metalness:.55,envMapIntensity:1.2}),.55),
 plain:aoPatch(new THREE.MeshStandardMaterial({map:texPlain,vertexColors:true,roughness:.9,metalness:0,envMapIntensity:.5}),.5),
 stone:aoPatch(new THREE.MeshStandardMaterial({map:texStone,vertexColors:true,roughness:.88,metalness:0,envMapIntensity:.5}),.5),
 roof:new THREE.MeshStandardMaterial({vertexColors:true,roughness:.92,metalness:0,envMapIntensity:.4})};
const PAL={
 resid:['#e3d3b6','#d6b892','#b8664c','#e8e0cf','#c9b597','#a9563f','#d9c9a9','#efe6d3'],
 glass:['#9fb6cc','#86a1ba','#a9bccb','#8ea4b5','#b3c2cd','#7f9bb6'],
 hotel:['#e7dcc8','#d2c2a8','#ddd3c0','#c8b9a0'],
 civic:['#e3d6b8','#d8c8a4','#c9b48c'],
 generic:['#ddd6ca','#cfc8bb','#c4bdb1','#e6e0d6','#d3c7b4','#bfb7aa','#d8cfc0'],
 plain:['#c4beb4','#b4b0a8','#cfcac0'],
 roof:['#8f9296','#a3a5a7','#9b9890','#b0aca3','#868a90','#a8a197']};
function styleOf(lm){
 const k=lm.kind;
 if(k==='office tower'||k==='high-rise'||(lm.height>=60)||(k==='office building'&&lm.height>=28))return['glass','glass'];
 if(k==='church'||k==='place of worship'||k==='town hall'||k==='museum'||k==='government building'||k==='library'||k==='university')return['stone','civic'];
 if(k==='warehouse'||k==='parking garage'||k==='store'||k==='shopping mall'||k==='grandstand'||k==='train station')return['plain','plain'];
 if(k==='apartment block'||k==='house')return['punched','resid'];
 if(k==='hotel')return['punched','hotel'];
 return['punched','generic']}
const pick=(arr,id,salt)=>arr[hashStr(id+(salt||''))%arr.length];

// ------------------------------------------------------------------ geometry helpers
function shapeOf(poly,holes){const s=new THREE.Shape(poly.map(p=>new THREE.Vector2(p[0],p[1])));
 for(const h of holes||[])if(h.length>=3)s.holes.push(new THREE.Path(h.map(p=>new THREE.Vector2(p[0],p[1]))));return s}
function extrude(poly,holes,h0,h1){const g=new THREE.ExtrudeGeometry(shapeOf(poly,holes),{depth:Math.max(.5,h1-h0),bevelEnabled:false,curveSegments:2});
 g.rotateX(-Math.PI/2);g.translate(0,h0,0);return g}
function sliceGroups(g,which){
 const out=new THREE.BufferGeometry(),ranges=g.groups.filter(r=>r.materialIndex===which);
 for(const name of ['position','normal','uv']){const a=g.attributes[name],n=a.itemSize;let len=0;for(const r of ranges)len+=r.count;
  const arr=new Float32Array(len*n);let o=0;for(const r of ranges){arr.set(a.array.subarray(r.start*n,(r.start+r.count)*n),o);o+=r.count*n}
  out.setAttribute(name,new THREE.BufferAttribute(arr,n))}
 return out}
function paint(g,color){const c=lin(color),n=g.attributes.position.count,a=new Float32Array(n*3);for(let i=0;i<n;i++){a[i*3]=c.r;a[i*3+1]=c.g;a[i*3+2]=c.b}g.setAttribute('color',new THREE.BufferAttribute(a,3));return g}
function merge(list){if(!list.length)return null;return THREE.BufferGeometryUtils.mergeBufferGeometries(list,false)}
function flatGeo(poly,holes,y){const g=new THREE.ShapeGeometry(shapeOf(poly,holes));g.rotateX(-Math.PI/2);g.translate(0,y,0);return g}
function strip(pts,w,y,list){
 const n=pts.length;if(n<2)return;const pos=[],L=[];
 for(let i=0;i<n;i++){const p=pts[i],a=pts[Math.max(0,i-1)],b=pts[Math.min(n-1,i+1)];
  let dx=b[0]-a[0],dy=b[1]-a[1];const l=Math.hypot(dx,dy)||1;dx/=l;dy/=l;let nx=-dy,ny=dx,m=1;
  if(i>0&&i<n-1){const d1=[p[0]-a[0],p[1]-a[1]],l1=Math.hypot(...d1)||1,n1=[-d1[1]/l1,d1[0]/l1];m=1/Math.max(.35,nx*n1[0]+ny*n1[1])}
  const hw=w/2*Math.min(m,2.5);L.push([p[0]+nx*hw,p[1]+ny*hw],[p[0]-nx*hw,p[1]-ny*hw])}
 for(let i=0;i<n-1;i++){const A=L[2*i],B=L[2*i+1],C=L[2*i+2],E=L[2*i+3];
  pos.push(A[0],y,-A[1],B[0],y,-B[1],C[0],y,-C[1], B[0],y,-B[1],E[0],y,-E[1],C[0],y,-C[1])}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.computeVertexNormals();list.push(g)}
function dashes(pts,w,y,on,off,list){let acc=0,draw=true,seg=[];const out=[];
 for(let i=0;i<pts.length-1;i++){const a=pts[i],b=pts[i+1],L=Math.hypot(b[0]-a[0],b[1]-a[1]);let t=0;
  while(t<L){const lim=(draw?on:off)-acc,step=Math.min(lim,L-t);const p=[a[0]+(b[0]-a[0])*(t/L),a[1]+(b[1]-a[1])*(t/L)];
   if(draw)seg.push(p);t+=step;acc+=step;if(acc>=(draw?on:off)-1e-6){if(draw){seg.push([a[0]+(b[0]-a[0])*(t/L),a[1]+(b[1]-a[1])*(t/L)]);out.push(seg);seg=[]}draw=!draw;acc=0}}}
 for(const s of out)if(s.length>=2)strip([s[0],s[s.length-1]],w,y,list)}
function pip(x,y,poly){let c=false;for(let i=0,j=poly.length-1;i<poly.length;j=i++){const a=poly[i],b=poly[j];if((a[1]>y)!==(b[1]>y)&&x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])c=!c}return c}
function bboxOf(poly){let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;for(const p of poly){x0=Math.min(x0,p[0]);x1=Math.max(x1,p[0]);y0=Math.min(y0,p[1]);y1=Math.max(y1,p[1])}return[x0,x1,y0,y1]}
function areaOf(poly){let s=0;for(let i=0;i<poly.length;i++){const a=poly[i],b=poly[(i+1)%poly.length];s+=a[0]*b[1]-b[0]*a[1]}return Math.abs(s/2)}
function rectPoly(l){const hx=l.sx/2,hy=l.sy/2;return[[l.cx-hx,l.cy-hy],[l.cx+hx,l.cy-hy],[l.cx+hx,l.cy+hy],[l.cx-hx,l.cy+hy]]}
const polyOf=l=>(l.poly&&l.poly.length>=3)?l.poly:rectPoly(l);
const anchorOf=l=>l.anchor?l.anchor:[l.cx,l.cy];

// ------------------------------------------------------------------ district layers -> round frame
function makeFrame(t){const c=Math.cos(t.theta),s=Math.sin(t.theta),ox=t.offset[0],oy=t.offset[1];
 return p=>{let x=p[0]-ox,y=p[1]-oy;if(t.mirror)x=-x;return[c*x-s*y,s*x+c*y]}}
function clipPoly(poly,H){ // Sutherland-Hodgman against the square |x|,|y| <= H
 let out=poly;
 const edges=[[p=>H-p[0],(a,b)=>[H,a[1]+(b[1]-a[1])*(H-a[0])/(b[0]-a[0])]],[p=>p[0]+H,(a,b)=>[-H,a[1]+(b[1]-a[1])*(-H-a[0])/(b[0]-a[0])]],
              [p=>H-p[1],(a,b)=>[a[0]+(b[0]-a[0])*(H-a[1])/(b[1]-a[1]),H]],[p=>p[1]+H,(a,b)=>[a[0]+(b[0]-a[0])*(-H-a[1])/(b[1]-a[1]),-H]]];
 for(const[inside,cut]of edges){const inp=out;out=[];if(!inp.length)break;let prev=inp[inp.length-1];
  for(const cur of inp){const ci=inside(cur)>=0,pi=inside(prev)>=0;
   if(ci){if(!pi)out.push(cut(prev,cur));out.push(cur)}else if(pi)out.push(cut(prev,cur));prev=cur}}
 return out}
function clipSeg(a,b,H){let t0=0,t1=1;const dx=b[0]-a[0],dy=b[1]-a[1];
 for(const[p,q]of[[-dx,a[0]+H],[dx,H-a[0]],[-dy,a[1]+H],[dy,H-a[1]]]){
  if(p===0){if(q<0)return null}else{const r=q/p;if(p<0){if(r>t1)return null;if(r>t0)t0=r}else{if(r<t0)return null;if(r<t1)t1=r}}}
 return[[a[0]+dx*t0,a[1]+dy*t0],[a[0]+dx*t1,a[1]+dy*t1]]}
function clipLine(pts,H){const runs=[];let cur=null;
 for(let i=0;i<pts.length-1;i++){const s=clipSeg(pts[i],pts[i+1],H);
  if(!s){cur=null;continue}
  if(cur&&Math.hypot(cur[cur.length-1][0]-s[0][0],cur[cur.length-1][1]-s[0][1])<1e-6)cur.push(s[1]);else{cur=[s[0],s[1]];runs.push(cur)}}
 return runs}
function toRoundFrame(L,t){
 const f=makeFrame(t),H=t.half,out={areas:[],roads:[],rails:[],rivers:[],bos:L.buildings_by_osm||null};
 for(const a of L.areas||[]){const poly=clipPoly(a.poly.map(f),H);if(poly.length<3)continue;
  out.areas.push({type:a.type,poly,holes:(a.holes||[]).map(h=>clipPoly(h.map(f),H)).filter(h=>h.length>=3&&areaOf(h)>1)})}
 for(const key of ['roads','rails','rivers'])for(const r of L[key]||[])for(const run of clipLine(r.pts.map(f),H))out[key].push({...r,pts:run});
 return out}

// ------------------------------------------------------------------ city build
let city=null;
function disposeGroup(g){g.traverse(o=>{if(o.geometry)o.geometry.dispose();if(o.material&&o.material.dispose&&!Object.values(MAT).includes(o.material))o.material.dispose()})}
function buildCity(round,layers){
 if(city){scene.remove(city);disposeGroup(city)}
 city=new THREE.Group();scene.add(city);
 const A=round.transform?round.transform.half:round.scene.area_half,lms=round.scene.landmarks,proc=!layers;
 const L=layers||{areas:[],roads:[],rails:[],rivers:[],bos:null};
 const outer=new THREE.Mesh(new THREE.PlaneGeometry(9000,9000),new THREE.MeshStandardMaterial({color:lin(proc?'#8e9a90':'#7f8c80'),roughness:1}));
 outer.rotation.x=-Math.PI/2;outer.position.y=-10;outer.receiveShadow=true;city.add(outer);
 const plinth=new THREE.Mesh(new THREE.BoxGeometry(A*2,10,A*2),[0,1,2,3,4,5].map(i=>new THREE.MeshStandardMaterial({color:lin(i===2?(proc?'#d3d6cf':'#d8d3c8'):'#59606b'),roughness:.95})));
 plinth.position.y=-5;plinth.receiveShadow=true;city.add(plinth);
 if(proc){const gh=new THREE.GridHelper(A*2,Math.round(A*2/20),0x8d948b,0xb2b8ae);gh.position.y=.15;gh.material.transparent=true;gh.material.opacity=.55;city.add(gh)}
 const flat={water:[],green:[],pitch:[],plaza:[],parking:[],playground:[],sand:[]};
 const ORDER={plaza:.06,parking:.08,sand:.09,green:.12,playground:.16,pitch:.2,water:.24};
 for(const a of L.areas){if(a.poly.length<3||!flat[a.type])continue;try{flat[a.type].push(flatGeo(a.poly,a.holes,ORDER[a.type]))}catch(e){}}
 if(proc){const LOT={park:'green','soccer field':'pitch',plaza:'plaza','parking lot':'parking',playground:'playground'};
  for(const l of lms){if(l.obstacle)continue;const k=LOT[l.kind];if(k)try{flat[k].push(flatGeo(polyOf(l),[],ORDER[k]));if(k==='pitch')L.areas.push({type:'pitch',poly:polyOf(l),holes:[]})}catch(e){}}}
 const AREA_MAT={water:{color:'#3f86c4',roughness:.08,metalness:.15,envMapIntensity:1.4},green:{color:'#86b46a',roughness:1},pitch:{color:'#5aa04f',roughness:1},
  plaza:{color:'#e4dccd',roughness:.95},parking:{color:'#a9a9ac',roughness:.95},playground:{color:'#d9b57f',roughness:1},sand:{color:'#e6d2a2',roughness:1}};
 for(const k in flat){const g=merge(flat[k]);if(!g)continue;const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({...AREA_MAT[k],color:lin(AREA_MAT[k].color),polygonOffset:true,polygonOffsetFactor:-1-ORDER[k]*10,polygonOffsetUnits:-2}));m.receiveShadow=true;city.add(m)}
 const pl=[];for(const a of L.areas)if(a.type==='pitch')strip([...a.poly,a.poly[0]],.35,.27,pl);
 if(pl.length){city.add(new THREE.Mesh(merge(pl),new THREE.MeshBasicMaterial({color:0xf4f4f0,polygonOffset:true,polygonOffsetFactor:-4,polygonOffsetUnits:-4})))}
 const rv=[];for(const r of L.rivers)strip(r.pts,r.cls==='river'?24:(r.cls==='canal'?12:4),.22,rv);
 if(rv.length)city.add(new THREE.Mesh(merge(rv),new THREE.MeshStandardMaterial({color:lin('#3f86c4'),roughness:.08,metalness:.15})));
 const RC={major:['primary','secondary','trunk','motorway','tertiary'],svc:['service','track'],ped:['pedestrian','footway','path','cycleway','steps']};
 const side=[],asM=[],asm=[],svc=[],ped=[],dash=[];
 for(const r of L.roads){const c=r.cls,w=r.w||6;
  if(RC.ped.includes(c)){strip(r.pts,Math.max(1.6,w),.3,ped);continue}
  if(RC.svc.includes(c)){strip(r.pts,w,.32,svc);continue}
  strip(r.pts,w+4,.28,side);strip(r.pts,w,.34,RC.major.includes(c)?asM:asm);
  if(c==='primary'||c==='secondary'||c==='trunk')dashes(r.pts,.3,.38,3,5,dash)}
 const rm=(list,col,rough,f)=>{const g=merge(list);if(!g)return;const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:lin(col),roughness:rough,polygonOffset:true,polygonOffsetFactor:f,polygonOffsetUnits:f*2}));m.receiveShadow=true;city.add(m)};
 rm(side,'#cfcbc3',.95,-3);rm(ped,'#ebe3d3',.95,-3.5);rm(svc,'#8e9095',.9,-4);rm(asm,'#6a6e75',.85,-4.5);rm(asM,'#565a62',.8,-5);
 if(dash.length)city.add(new THREE.Mesh(merge(dash),new THREE.MeshBasicMaterial({color:0xf2efe6,polygonOffset:true,polygonOffsetFactor:-6,polygonOffsetUnits:-12})));
 const rl=[];for(const r of L.rails)strip(r.pts,r.cls==='tram'?1.6:3.2,.4,rl);
 if(rl.length){const m=new THREE.Mesh(merge(rl),new THREE.MeshStandardMaterial({color:lin('#6b5d52'),roughness:.9,polygonOffset:true,polygonOffsetFactor:-6,polygonOffsetUnits:-12}));m.receiveShadow=true;city.add(m)}
 // buildings (geometry from landmarks, already in the round frame; colours from buildings_by_osm when present)
 const walls={punched:[],glass:[],plain:[],stone:[]},roofs=[],special=[],bl=[];
 for(const lm of lms){if(!lm.obstacle)continue;bl.push(lm);
  const v=(L.bos&&lm.osm&&L.bos[lm.osm])||{},[mk,pk]=styleOf(lm);
  const facade=(typeof v.facade==='string'&&v.facade)||(proc&&COLOR_HEX[lm.color])||pick(PAL[pk],lm.id);
  const roofC=(typeof v.roof==='string'&&v.roof)||pick(PAL.roof,lm.id,'r');
  if(lm.kind==='tower'&&lm.height>150&&lm.poly){special.push(lm);continue}
  let g;try{g=extrude(polyOf(lm),[],0,lm.height||6)}catch(e){continue}
  walls[mk].push(paint(sliceGroups(g,1),facade));roofs.push(paint(sliceGroups(g,0),roofC));g.dispose()}
 for(const k in walls){const g=merge(walls[k]);if(!g)continue;const m=new THREE.Mesh(g,MAT[k]);m.castShadow=m.receiveShadow=true;city.add(m);
  city.add(new THREE.LineSegments(new THREE.EdgesGeometry(g,35),new THREE.LineBasicMaterial({color:0x1d232c,transparent:true,opacity:.22})))}
 {const g=merge(roofs);if(g){const m=new THREE.Mesh(g,MAT.roof);m.castShadow=m.receiveShadow=true;city.add(m)}}
 for(const lm of special)city.add(tvTower(lm));
 {const r=rng(99),boxes=[];for(const lm of bl){if(lm.kind==='tower')continue;const poly=polyOf(lm),a=areaOf(poly);if(a<350)continue;
   const k=Math.min(4,1+(a/900|0)),[x0,x1,y0,y1]=bboxOf(poly);
   for(let i=0;i<k*3&&boxes.length<3000;i++){const x=x0+(x1-x0)*r(),y=y0+(y1-y0)*r();if(!pip(x,y,poly)||!pip(x+3,y+3,poly)||!pip(x-3,y-3,poly))continue;
    boxes.push([x,y,lm.height,1.5+r()*2.5,1.5+r()*2.5,1+r()*1.6]);if(boxes.length%3===0)break}}
  if(boxes.length){const im=new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshStandardMaterial({color:lin('#b9bcc0'),roughness:.7}),boxes.length);
   const M=new THREE.Matrix4();boxes.forEach((b,i)=>{M.compose(P(b[0],b[1],b[2]+b[5]/2),new THREE.Quaternion(),new THREE.Vector3(b[3],b[5],b[4]));im.setMatrixAt(i,M)});im.castShadow=true;city.add(im)}}
 if(!proc)city.add(trees(L,bl,A,round.round_id));
 // shadow frustum follows the scene size
 const e=A*1.45;Object.assign(sun.shadow.camera,{left:-e,right:e,top:e,bottom:-e});sun.shadow.camera.updateProjectionMatrix();
 return A}
function tvTower(lm){
 const g=new THREE.Group(),h=lm.height,[x,y]=anchorOf(lm);
 const conc=new THREE.MeshStandardMaterial({color:lin('#e9e7e2'),roughness:.6});
 const shaft=new THREE.Mesh(new THREE.CylinderGeometry(4.5,8,h*.56,40),conc);shaft.position.copy(P(x,y,h*.28));
 const ball=new THREE.Mesh(new THREE.SphereGeometry(16,48,32),new THREE.MeshStandardMaterial({color:lin('#9aa6b2'),roughness:.25,metalness:.7,envMapIntensity:1.3}));ball.position.copy(P(x,y,h*.57));
 const ring=new THREE.Mesh(new THREE.CylinderGeometry(5.2,5.2,h*.1,32),conc);ring.position.copy(P(x,y,h*.67));
 const ant1=new THREE.Mesh(new THREE.CylinderGeometry(2.2,2.8,h*.14,16),new THREE.MeshStandardMaterial({color:lin('#d64541'),roughness:.6}));ant1.position.copy(P(x,y,h*.79));
 const ant2=new THREE.Mesh(new THREE.CylinderGeometry(.9,1.6,h*.15,12),conc);ant2.position.copy(P(x,y,h*.93));
 for(const m of [shaft,ball,ring,ant1,ant2]){m.castShadow=true;m.receiveShadow=true;g.add(m)}
 const bm=new THREE.Mesh(extrude(lm.poly,[],0,6),conc);bm.castShadow=bm.receiveShadow=true;g.add(bm);
 return g}
function trees(L,blds0,A0,seedStr){
 const r=rng(hashStr(seedStr||'x')),pts=[],A=A0-3;
 const blds=blds0.map(b=>({poly:polyOf(b),bb:bboxOf(polyOf(b))}));
 const free=(x,y,cl)=>{if(Math.abs(x)>A||Math.abs(y)>A)return false;for(const o of blds){const bb=o.bb;if(x<bb[0]-cl||x>bb[1]+cl||y<bb[2]-cl||y>bb[3]+cl)continue;if(pip(x,y,o.poly))return false;
   for(let k=0;k<o.poly.length;k++){const a=o.poly[k],c=o.poly[(k+1)%o.poly.length],dx=c[0]-a[0],dy=c[1]-a[1],L2=dx*dx+dy*dy||1,t=Math.max(0,Math.min(1,((x-a[0])*dx+(y-a[1])*dy)/L2));if(Math.hypot(x-a[0]-t*dx,y-a[1]-t*dy)<cl)return false}}return true};
 for(const a of L.areas.filter(a=>a.type==='green')){const[x0,x1,y0,y1]=bboxOf(a.poly),ar=areaOf(a.poly);if(ar<60)continue;const sp=ar>3000?10:8;
  for(let x=x0+sp/2;x<x1;x+=sp)for(let y=y0+sp/2;y<y1;y+=sp){const jx=x+(r()-.5)*sp*.8,jy=y+(r()-.5)*sp*.8;if(r()<.25)continue;if(pip(jx,jy,a.poly)&&free(jx,jy,3))pts.push([jx,jy,.75+r()*.6]);if(pts.length>2000)break}}
 for(const rd of L.roads){if(!['residential','secondary','tertiary','primary','living_street'].includes(rd.cls))continue;const off=(rd.w||6)/2+2.6;
  for(let i=0;i<rd.pts.length-1;i++){const a=rd.pts[i],b=rd.pts[i+1],Lg=Math.hypot(b[0]-a[0],b[1]-a[1]);if(Lg<1)continue;const nx=-(b[1]-a[1])/Lg,ny=(b[0]-a[0])/Lg;
   for(let t=6;t<Lg-4;t+=13){for(const s of[-1,1]){const x=a[0]+(b[0]-a[0])*t/Lg+nx*off*s,y=a[1]+(b[1]-a[1])*t/Lg+ny*off*s;if(r()<.35)continue;if(free(x,y,2.5))pts.push([x,y,.6+r()*.35])}}}if(pts.length>3000)break}
 const grp=new THREE.Group();if(!pts.length)return grp;
 const crown=new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1,1),new THREE.MeshStandardMaterial({roughness:.95,flatShading:true}),pts.length);
 const trunk=new THREE.InstancedMesh(new THREE.CylinderGeometry(.18,.26,1,6),new THREE.MeshStandardMaterial({color:lin('#6b5440'),roughness:1}),pts.length);
 const M=new THREE.Matrix4(),q=new THREE.Quaternion();const GR=['#5f8f45','#6e9c4b','#4f7f3d','#7aa553','#58894a','#86ad5c'];
 pts.forEach((p,i)=>{const s=p[2]*(3.2+r()*1.6);M.compose(P(p[0],p[1],2.4*p[2]+s*.85),q,new THREE.Vector3(s,s*1.15,s));crown.setMatrixAt(i,M);crown.setColorAt(i,lin(GR[i%GR.length]).multiplyScalar(.85+r()*.3));
  M.compose(P(p[0],p[1],1.6*p[2]),q,new THREE.Vector3(p[2],3.2*p[2],p[2]));trunk.setMatrixAt(i,M)});
 crown.castShadow=trunk.castShadow=true;crown.receiveShadow=true;grp.add(crown,trunk);return grp}

// ------------------------------------------------------------------ round overlay (no-fly, goal, tracks, drones)
const ROUTE_VS='varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}';
const ROUTE_FS='uniform float uT,uP,uGlow,uAlpha;uniform vec3 uA,uB;varying vec2 vUv;void main(){float u=vUv.x;if(u>uP+.002)discard;vec3 c=mix(uA,uB,smoothstep(0.,1.,u));float run=pow(max(0.,1.-abs(fract(u*4.-uT*.35)-.5)*6.),3.);float rim=1.-abs(vUv.y-.5)*2.;c=c*(.75+.6*rim)+vec3(1.)*run*.5;float a=uGlow>.5?(.16+.35*run)*rim:1.;gl_FragColor=vec4(c,a*uAlpha);}';
function routeMats(hex){
 const mk=()=>new THREE.ShaderMaterial({transparent:true,depthWrite:false,uniforms:{uT:{value:0},uP:{value:1},uA:{value:lin(hex)},uB:{value:lin(hex).lerp(new THREE.Color(1,1,1),.35)},uGlow:{value:0},uAlpha:{value:1}},vertexShader:ROUTE_VS,fragmentShader:ROUTE_FS});
 const route=mk(),glow=mk(),xray=mk();glow.uniforms.uGlow.value=1;glow.blending=THREE.AdditiveBlending;xray.uniforms.uAlpha.value=.38;xray.depthTest=false;
 return{route,glow,xray}}
let ov=null,miners=[],labels=[],goalRing=null,wpGroup=null,windArrow=null,windV=[0,0],round=null,selUid=null,playT=0,playMax=1,playing=false,sceneHalf=200;
function addLabel(text,pos,color){const el=document.createElement('div');el.className='lab';el.textContent=text;el.style.color=color;view.appendChild(el);labels.push({el,pos})}
function makeDrone(hex){const g=new THREE.Group();const dark=new THREE.MeshStandardMaterial({color:lin('#1d232c'),roughness:.5,metalness:.3});
 g.add(new THREE.Mesh(new THREE.BoxGeometry(2.4,.7,2.4),dark));
 const top=new THREE.Mesh(new THREE.SphereGeometry(.9,16,8,0,Math.PI*2,0,Math.PI/2),new THREE.MeshStandardMaterial({color:lin(hex),emissive:lin(hex),emissiveIntensity:.8}));top.position.y=.3;g.add(top);
 g.userData.rot=[];for(const[a,b]of[[1,1],[-1,1],[1,-1],[-1,-1]]){const arm=new THREE.Mesh(new THREE.BoxGeometry(2.6,.18,.3),dark);arm.position.set(a*.95,.1,b*.95);arm.rotation.y=Math.atan2(b,a)*-1;g.add(arm);
  const rotor=new THREE.Mesh(new THREE.CylinderGeometry(1.15,1.15,.06,20),new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:.35}));rotor.position.set(a*1.9,.35,b*1.9);g.add(rotor);g.userData.rot.push(rotor)}
 g.traverse(o=>{if(o.isMesh)o.castShadow=true});g.scale.setScalar(1.7);return g}
function outline(lm,color,h){const g=new THREE.Group();let ex;try{ex=extrude(polyOf(lm),[],0,Math.max(h,.6))}catch(e){return g}
 const e=new THREE.LineSegments(new THREE.EdgesGeometry(ex,20),new THREE.LineBasicMaterial({color,transparent:true,opacity:.95,depthTest:false}));e.renderOrder=5;g.add(e);
 const f=new THREE.Mesh(ex,new THREE.MeshBasicMaterial({color,transparent:true,opacity:h>1?.22:.4,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-8,polygonOffsetUnits:-8}));f.renderOrder=4;g.add(f);return g}
function ringPts(cx,cy,r,y,n){const a=[];for(let i=0;i<n;i++){const t=i/n*Math.PI*2;a.push(P(cx+Math.cos(t)*r,cy+Math.sin(t)*r,y))}return a}
function addNoFly(z,idx){
 const col=0xff3b3b,top=(z.ceiling_m!=null?z.ceiling_m:400),mat=()=>new THREE.MeshBasicMaterial({color:col,transparent:true,opacity:.15,depthWrite:false,side:THREE.DoubleSide});
 let cx,cy;
 if(z.shape==='circle'){[cx,cy]=z.center;
  const cyl=new THREE.Mesh(new THREE.CylinderGeometry(z.radius,z.radius,top,56,1,true),mat());cyl.position.copy(P(cx,cy,top/2));cyl.renderOrder=3;ov.add(cyl);
  const disc=new THREE.Mesh(new THREE.CircleGeometry(z.radius,56),new THREE.MeshBasicMaterial({color:col,transparent:true,opacity:.3,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-9,polygonOffsetUnits:-18}));disc.rotation.x=-Math.PI/2;disc.position.copy(P(cx,cy,.6));disc.renderOrder=3;ov.add(disc);
  for(const y of[.7,top]){const l=new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(ringPts(cx,cy,z.radius,y,72)),new THREE.LineBasicMaterial({color:0xff6a6a,transparent:true,opacity:y>1?.5:.95}));l.renderOrder=6;ov.add(l)}
 }else{const poly=z.poly||[];if(poly.length<3)return;let ex;try{ex=extrude(poly,[],0,top)}catch(e){return}
  const m=new THREE.Mesh(ex,mat());m.renderOrder=3;ov.add(m);
  const fl=new THREE.Mesh(flatGeo(poly,[],.6),new THREE.MeshBasicMaterial({color:col,transparent:true,opacity:.3,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-9,polygonOffsetUnits:-18}));fl.renderOrder=3;ov.add(fl);
  const e=new THREE.LineSegments(new THREE.EdgesGeometry(ex,20),new THREE.LineBasicMaterial({color:0xff6a6a,transparent:true,opacity:.7}));e.renderOrder=6;ov.add(e);
  const b=bboxOf(poly);cx=(b[0]+b[1])/2;cy=(b[2]+b[3])/2}
 addLabel('no-fly '+(z.id||('#'+(idx+1))),P(cx,cy,60),'#ff9d9d')}
function buildWind(wind,A){
 const wx=wind.vector_10m[0],wy=wind.vector_10m[1],sp=Math.hypot(wx,wy);windV=[wx,wy];
 $('windV').textContent=fx(sp,1)+' m/s';
 if(sp<.05)return;
 const ux=wx/sp,uy=wy/sp,len=30+sp*14;
 const org=P(-ux*A*.62-uy*A*.0,-uy*A*.62,120);
 windArrow=new THREE.ArrowHelper(new THREE.Vector3(ux,0,-uy),org,len,0xffb347,len*.28,len*.16);
 windArrow.traverse(o=>{if(o.material){o.material.depthTest=false;o.renderOrder=8}});ov.add(windArrow);
 addLabel('wind '+fx(sp,1)+' m/s '+compass(wx,wy),P(-ux*A*.62+ux*len*.5,-uy*A*.62+uy*len*.5,134),'#ffb347')}
function lineFrom(pts,hex,op){const l=new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color:hex,transparent:true,opacity:op,depthTest:false}));l.renderOrder=6;return l}
function buildRound(r){
 if(ov){scene.remove(ov);disposeGroup(ov)}labels.forEach(l=>l.el.remove());labels=[];miners=[];goalRing=null;windArrow=null;wpGroup=null;
 ov=new THREE.Group();scene.add(ov);
 const A=sceneHalf,lms=r.scene.landmarks,byId={};for(const lm of lms)byId[lm.id]=lm;
 const tgt=byId[r.truth.target_id],desc=r.truth.desc||{};
 if(tgt){ov.add(outline(tgt,0xff5fa2,tgt.obstacle?tgt.height:0));const[ax,ay]=anchorOf(tgt);addLabel('target: '+tgt.kind+(tgt.name?' - '+tgt.name:''),P(ax,ay,(tgt.height||0)+14),'#ff8fc0')}
 if(desc.anchor_kind&&!['building','high-rise'].includes(desc.anchor_kind)){
  for(const a of lms.filter(l=>l.kind===desc.anchor_kind&&l.id!==r.truth.target_id).slice(0,2)){ov.add(outline(a,0xffd166,a.obstacle?a.height:0));const[ax,ay]=anchorOf(a);addLabel('landmark: '+a.kind,P(ax,ay,(a.height||0)+10),'#ffd166')}}
 // hidden goal
 const g=r.truth.goal;
 const beam=new THREE.Mesh(new THREE.CylinderGeometry(1.2,4,120,24,1,true),new THREE.ShaderMaterial({transparent:true,depthWrite:false,blending:THREE.AdditiveBlending,side:THREE.DoubleSide,
  uniforms:{c:{value:lin('#ff5fa2')}},vertexShader:ROUTE_VS,fragmentShader:'uniform vec3 c;varying vec2 vUv;void main(){gl_FragColor=vec4(c,(1.-vUv.y)*.45);}'}));
 beam.position.copy(P(g[0],g[1],g[2]+60));ov.add(beam);
 goalRing=new THREE.Mesh(new THREE.TorusGeometry(r.truth.radius,.35,10,64),new THREE.MeshBasicMaterial({color:0xff5fa2}));goalRing.rotation.x=Math.PI/2;goalRing.position.copy(P(...g));ov.add(goalRing);
 const gs=new THREE.Mesh(new THREE.SphereGeometry(r.truth.radius,24,16),new THREE.MeshBasicMaterial({color:0xff5fa2,transparent:true,opacity:.16,depthWrite:false}));gs.position.copy(P(...g));ov.add(gs);
 addLabel('hidden goal',P(g[0],g[1],g[2]+8),'#ff8fc0');
 // take-off pad
 const st=r.start;const pad=new THREE.Mesh(new THREE.CircleGeometry(7,40),new THREE.MeshBasicMaterial({map:texHeli,transparent:true,polygonOffset:true,polygonOffsetFactor:-10,polygonOffsetUnits:-20}));
 pad.rotation.x=-Math.PI/2;pad.position.copy(P(st[0],st[1],.45));ov.add(pad);addLabel('take-off',P(st[0],st[1],12),'#ffffff');
 // north marker (instructions use round-frame compass directions)
 addLabel('N',P(0,A+2,2),'#ffffff');
 const nm=new THREE.Mesh(new THREE.ConeGeometry(5,14,3),new THREE.MeshBasicMaterial({color:0xffffff}));nm.position.copy(P(0,A+8,6));nm.rotation.x=0;ov.add(nm);
 // no-fly + wind
 ((r.constraints&&r.constraints.no_fly)||[]).forEach(addNoFly);
 if(r.constraints&&r.constraints.wind&&r.constraints.wind.vector_10m)buildWind(r.constraints.wind,A);
 // reference
 const rt=(r.reference&&r.reference.track)||[];
 if(rt.length>1)ov.add(lineFrom(rt.map(p=>P(...p)),0xffffff,.4));
 // miners
 let maxT=1;
 (r.miners||[]).forEach((m,i)=>{const res=m.result||{},tr=res.track||[];if(tr.length<2)return;
  const hex=MINER_COLORS[i%MINER_COLORS.length],pts=tr.map(p=>P(...p)),fl=res.flight||{};
  const T=Math.max(1,fl.time_s||(tr.length-1)*.5),mats=routeMats(hex),mm={uid:m.uid,idx:i,hex,pts,T,mats,m};
  const curve=new THREE.CatmullRomCurve3(pts,false,'centripetal',.2),segs=Math.min(900,pts.length*4);
  const tg=new THREE.TubeGeometry(curve,segs,1.3,10,false);
  const t0=new THREE.Mesh(tg,mats.xray);t0.renderOrder=9;ov.add(t0);const t1=new THREE.Mesh(tg,mats.route);t1.renderOrder=7;ov.add(t1);
  const t2=new THREE.Mesh(new THREE.TubeGeometry(curve,segs,3.6,12,false),mats.glow);t2.renderOrder=8;ov.add(t2);
  mm.drone=makeDrone(hex);mm.drone.position.copy(pts[pts.length-1]);ov.add(mm.drone);
  miners.push(mm);maxT=Math.max(maxT,T)});
 playMax=maxT;playT=playMax;playing=false;applyProgress();applySel();
 setPlayLabel()}
function applyProgress(){for(const mm of miners){const p=Math.min(1,playT/mm.T);for(const k of['route','glow','xray'])mm.mats[k].uniforms.uP.value=p;placeDrone(mm)}}
function placeDrone(mm){const n=mm.pts.length-1,f=Math.min(1,playT/mm.T)*n,i=Math.min(n-1,Math.floor(f)),k=f-i;mm.drone.position.copy(mm.pts[i]).lerp(mm.pts[i+1],k)}
function applySel(){
 for(const mm of miners){const on=selUid==null||selUid===mm.uid,a=on?1:.22;
  mm.mats.route.uniforms.uAlpha.value=a;mm.mats.glow.uniforms.uAlpha.value=on?1:.1;mm.mats.xray.uniforms.uAlpha.value=.38*a;mm.drone.visible=true;mm.drone.scale.setScalar(on&&selUid!=null?2.2:1.7)}
 if(wpGroup){ov.remove(wpGroup);disposeGroup(wpGroup);wpGroup=null}
 const mm=miners.find(x=>x.uid===selUid);
 if(mm){const wps=((mm.m.answer||{}).waypoints||[]).map(p=>P(...p));wpGroup=new THREE.Group();
  if(wps.length){const st=round?P(...round.start):wps[0];wpGroup.add(lineFrom([st,...wps],0xffffff,.8));
   const drops=[];for(const w of wps){drops.push(w,new THREE.Vector3(w.x,.5,w.z));const o=new THREE.Mesh(new THREE.OctahedronGeometry(1.3),new THREE.MeshBasicMaterial({color:0xffffff}));o.position.copy(w);wpGroup.add(o)}
   wpGroup.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(drops),new THREE.LineBasicMaterial({color:0xffffff,transparent:true,opacity:.3})))}
  ov.add(wpGroup)}
 document.querySelectorAll('#mt tr[data-uid]').forEach(tr=>tr.setAttribute('aria-selected',String(selUid!=null&&String(selUid)===tr.dataset.uid)));
 document.querySelectorAll('#legend button[data-uid]').forEach(b=>b.setAttribute('aria-pressed',String(selUid!=null&&String(selUid)===b.dataset.uid)))}
function setSel(uid){selUid=(selUid===uid)?null:uid;applySel()}
function setPlayLabel(){const b=$('bPlay');b.setAttribute('aria-pressed',String(playing));b.innerHTML=playing?'&#10226; Restart':'&#9654; Fly'}

// ------------------------------------------------------------------ camera
let camGoal=null,follow=false,isTop=false;
function frame(instant){
 const pts=[P(...round.start),P(...round.truth.goal)];for(const mm of miners)for(let i=0;i<mm.pts.length;i+=6)pts.push(mm.pts[i]);
 const box=new THREE.Box3().setFromPoints(pts),c=box.getCenter(new THREE.Vector3()),s=box.getSize(new THREE.Vector3());
 const maxH=Math.max(0,...round.scene.landmarks.map(l=>l.height||0));
 const span=Math.max(300,Math.hypot(s.x,s.z)*1.35+s.y*.7,sceneHalf*2.3)+maxH*.9;
 const dir=new THREE.Vector3(.62,0,.78).normalize(),el=THREE.MathUtils.degToRad(38);
 c.y=Math.min(c.y,40)*.5;
 camGoal={target:c,pos:c.clone().add(dir.multiplyScalar(Math.cos(el)*span)).add(new THREE.Vector3(0,Math.sin(el)*span,0))};
 if(instant){ctr.target.copy(camGoal.target);cam.position.copy(camGoal.pos);camGoal=null}}
function topView(){camGoal={target:new THREE.Vector3(0,0,0),pos:new THREE.Vector3(0,sceneHalf*2.9,1)}}

// ------------------------------------------------------------------ data / UI state
let summary=null,list=[],curId=null,openToken=0,districtCache=new Map(),roundCache=new Map();
const nfTxt=n=>n?String(n):'0';

function setError(msg){const e=$('err');if(msg){e.textContent=msg;e.classList.add('on')}else{e.classList.remove('on');e.textContent=''}}
function renderStatus(){
 const v=(summary&&summary.validator)||{},live=v.mode==='live';
 $('stMode').innerHTML=demo?'<span class="badge demo"><i></i>offline demo</span>':(live?'<span class="badge live"><i></i>live</span>':'<span class="badge dry"><i></i>dry run</span>');
 const note=$('modeNote');
 if(demo){note.className='';note.textContent='Offline demo: the live API is unreachable, showing bundled sample rounds saved earlier.'}
 else if(live){note.className='live';note.textContent='Live: subnet netuid '+(v.netuid!=null?v.netuid:'?')+', validator uid '+(v.uid!=null?v.uid:'?')+(v.hotkey?', hotkey '+short(v.hotkey):'')+'. Scores come from real miners registered on chain.'}
 else{note.className='';note.textContent='Dry run — subnet not registered on chain yet; scores from local test miners'}
 $('stRounds').textContent=v.rounds_total!=null?v.rounds_total:'-';
 const lt=list[0]&&list[0].ts;$('stLast').textContent=lt?ago(lt):'-';$('stLast').title=lt?absTime(lt):'';
 $('stDist').textContent=(v.districts||[]).length||'-';
 $('stProto').textContent=v.protocol||'drone-planner-v3';
 const vc=$('stValChip');if(live){vc.hidden=false;$('stVal').textContent='netuid '+v.netuid+' / uid '+v.uid}else vc.hidden=true;
 renderRunCommands();
 renderLeaderboard()}
function renderLeaderboard(){
 const lb=((summary&&summary.validator&&summary.validator.leaderboard)||[]).slice().sort((a,b)=>(b.ema||0)-(a.ema||0));
 const wmax=Math.max(1e-9,...lb.map(x=>x.weight||0));
 $('lb').innerHTML=lb.length?lb.map((x,i)=>`<tr><td>${i+1}</td><td title="${esc(x.hotkey)}">${esc(x.name||('uid '+x.uid))} <span class="mut">uid ${x.uid}</span></td><td class="num ${scCls(x.ema)}">${fx(x.ema,3)}</td><td class="num">${fx(x.weight,3)}</td><td><div class="bar"><i style="width:${Math.round((x.weight||0)/wmax*100)}%"></i></div></td></tr>`).join(''):'<tr><td colspan="5" class="mut">No miners scored yet.</td></tr>'}
function renderList(){
 $('rcount').textContent='latest '+list.length;
 $('rlist').innerHTML=list.map(r=>{const place=r.district?esc(r.title||r.district):'Procedural city';
  return `<button class="rrow" role="listitem" data-id="${esc(r.round_id)}" aria-current="${r.round_id===curId}">
   <div class="t"><span title="${esc(absTime(r.ts))}">${ago(r.ts)}</span><span>${esc(r.goal_type||'')}</span></div>
   <div class="p">${place}</div><div class="i">${esc(r.instruction)}</div>
   <div class="m"><span class="pill ${r.no_fly?'nf':''}">no-fly ${nfTxt(r.no_fly)}</span><span class="pill">best <b class="${scCls(r.best)}">${fx(r.best)}</b></span><span class="pill">${r.miners||0} miners</span></div></button>`}).join('')||'<p class="mut">No rounds yet.</p>'}
function markCurrent(){document.querySelectorAll('#rlist .rrow').forEach(b=>b.setAttribute('aria-current',String(b.dataset.id===curId)))}

function renderRoundInfo(r){
 const place=r.district?(r.district.title||r.district.name):'Procedural city',nf=(r.constraints.no_fly||[]);
 $('instr').textContent=r.instruction;
 const w=r.constraints.wind.vector_10m,sp=Math.hypot(w[0],w[1]);
 $('instrMeta').textContent=place+' · goal: '+r.truth.goal_type+' · '+nf.length+' no-fly · wind '+fx(sp,1)+' m/s';
 $('roundTitle').textContent='· '+place;
 $('attr').hidden=!r.district;
 const kv=[['Round',r.round_id],['Time',absTime(r.ts)+' ('+ago(r.ts)+')'],['Mode',r.mode+(r.netuid!=null?', netuid '+r.netuid:'')],
  ['Area',(r.district?'real district, ':'procedural, ')+fx((r.transform?r.transform.half:r.scene.area_half)*2,0)+' x '+fx((r.transform?r.transform.half:r.scene.area_half)*2,0)+' m'],
  ['Goal',r.truth.goal_type+(r.truth.desc&&r.truth.desc.kind?' / '+r.truth.desc.kind:'')+', tolerance '+r.truth.radius+' m'],
  ['No-fly zones',nf.length?nf.map(z=>z.id+' ('+z.shape+(z.radius?' r='+fx(z.radius,0)+' m':'')+')').join(', '):'none'],
  ['Wind',fx(sp,1)+' m/s toward '+compass(w[0],w[1])+' (10 m height, log profile)']];
 $('roundKv').innerHTML=kv.map(([k,v])=>`<b>${esc(k)}</b><span>${esc(v)}</span>`).join('');
 // miner table
 const ms=r.miners||[];
 $('mt').innerHTML=ms.length?ms.map((m,i)=>{const a=m.answer||{},res=m.result||{},f=res.flight||{},hex=MINER_COLORS[i%MINER_COLORS.length],hasTr=(res.track||[]).length>1;
  const err=res.error||f.error||(m.status&&m.status!=='ok'?m.status:'')||'';
  const yn=(v,good)=>v==null?'<span class="mut">-</span>':(v===good?'<span class="ok">yes</span>':'<span class="bad">no</span>');
  return `<tr ${hasTr?`tabindex="0" data-uid="${m.uid}" aria-selected="false"`:''}>
   <td><span class="dot" style="background:${hex}"></span>${esc(minerName(m))} <span class="mut">uid ${esc(m.uid)}</span></td>
   <td title="${esc(a.model)}">${esc((a.model||'-').slice(0,34))}${a.model&&a.model.length>34?'&hellip;':''}</td>
   <td>${res.target_ok==null?'<span class="mut">-</span>':(res.target_ok?'<span class="ok">ok</span>':'<span class="bad">wrong</span>')}</td>
   <td>${yn(f.reached,true)}</td>
   <td class="num ${f.nofly_s>0?'bad':''}" ${f.nofly_zones&&f.nofly_zones.length?`title="zones: ${esc(f.nofly_zones.join(', '))}"`:''}>${fx(f.nofly_s,1)}</td>
   <td>${f.collision?'<span class="bad">'+esc(f.collision)+'</span>':'<span class="mut">none</span>'}</td>
   <td class="num">${fx(f.time_s,1)}</td>
   <td class="num ${scCls(res.score)}"><b>${fx(res.score)}</b></td>
   <td class="num">${fx(res.proximity)}</td><td class="num">${fx(res.efficiency)}</td><td class="num">${fx(res.time)}</td><td class="num">${fx(res.clearance)}</td>
   <td class="${err?'bad':'mut'}" title="${esc(err)}">${esc(err?err.slice(0,40):'-')}</td></tr>`}).join(''):'<tr><td colspan="13" class="mut">No answers in this round.</td></tr>';
 // legend
 let lg=ms.map((m,i)=>((m.result||{}).track||[]).length>1?`<button class="lg" data-uid="${m.uid}" aria-pressed="false"><i style="background:${MINER_COLORS[i%MINER_COLORS.length]}"></i>${esc(minerName(m))} ${fx((m.result||{}).score)}</button>`:'').join('');
 lg+=`<span class="lg"><i style="background:rgba(255,255,255,.55);height:2px"></i>reference path</span><span class="lg"><i style="background:#ff5fa2"></i>hidden goal / target</span><span class="lg"><i class="sq"></i>no-fly zone (all altitudes)</span><span class="lg"><i style="background:#ffb347"></i>wind</span>`;
 $('legend').innerHTML=lg}

async function loadDistrict(name){
 if(districtCache.has(name))return districtCache.get(name);
 const d=await api('/districts/'+encodeURIComponent(name));districtCache.set(name,d);return d}
async function loadRound(id){
 if(roundCache.has(id))return roundCache.get(id);
 const r=await api('/rounds/'+encodeURIComponent(id));roundCache.set(id,r);if(roundCache.size>20)roundCache.delete(roundCache.keys().next().value);return r}
function setLoading(msg){const l=$('loading');if(msg){l.textContent=msg;l.style.display='flex'}else l.style.display='none'}

async function openRound(id,opts){
 const tok=++openToken;curId=id;markCurrent();setLoading('Loading round…');
 try{
  const r=await loadRound(id);if(tok!==openToken)return;
  let layers=null,note='';
  if(r.district&&r.transform){
   try{const d=await loadDistrict(r.district.name);if(tok!==openToken)return;layers=toRoundFrame(d.layers||{},r.transform)}
   catch(e){note=' (district layers unavailable: '+e.message+')'}}
  setLoading('Building the city…');
  await new Promise(res=>setTimeout(res,20));if(tok!==openToken)return;
  round=r;selUid=null;sceneHalf=buildCity(r,layers);buildRound(r);renderRoundInfo(r);frame(true);
  if(isTop)topView();
  setLoading(note?('Showing buildings only'+note):null);if(note)setTimeout(()=>{if(tok===openToken)setLoading(null)},4000);
  applySel();
  if(!(opts&&opts.noHash)){history.replaceState(null,'','#round='+encodeURIComponent(id))}
 }catch(e){if(tok!==openToken)return;setLoading('Could not load round '+id+': '+e.message)}}

async function refresh(first){
 try{
  const [s,l]=await Promise.all([api('/summary'),api('/rounds?limit=30')]);
  summary=s;list=l.rounds||s.rounds||[];
  if(first&&demo===false)setError('');
 }catch(e){
  if(!demo){ // fall back to the bundled demo once
   demo=true;setError('Live API unreachable ('+(API)+': '+e.message+'). Showing the bundled offline demo data.');
   try{const [s,l]=await Promise.all([api('/summary'),api('/rounds?limit=30')]);summary=s;list=l.rounds||[]}catch(e2){setError('API unreachable and the demo data failed to load: '+e2.message);return}
  }else{
   // already in demo: try to get back to live
   try{const probe=await fetchJSON(API+'/summary',8000);demo=false;setError('');summary=probe;const l=await fetchJSON(API+'/rounds?limit=30');list=l.rounds||[];roundCache.clear()}catch(e3){}
  }}
 renderStatus();renderList();markCurrent()}

// ------------------------------------------------------------------ run-a-miner block
function renderRunCommands(){
 const nu=(summary&&summary.validator&&summary.validator.netuid!=null)?summary.validator.netuid:NETUID;
 const nus=nu!=null?String(nu):'<NETUID>';
 $('cmdClone').textContent='git clone '+REPO_URL.replace('/tree/planner-subnet','.git')+' -b planner-subnet\ncd knx-subnet-drone-navigation';
 $('cmdReg').textContent='btcli wallet new_coldkey --wallet.name w\nbtcli wallet new_hotkey --wallet.name w --wallet.hotkey h\nbtcli subnet register --netuid '+nus+' \\\n  --subtensor.chain_endpoint '+CHAIN_ENDPOINT+' \\\n  --wallet.name w --wallet.hotkey h';
 $('cmdConst').textContent='CHAIN_ENDPOINT = "'+CHAIN_ENDPOINT+'"\nNETUID = '+(nu!=null?nu:'None  # TBA (registration pending)')+'\nREPO_URL = "'+REPO_URL+'"';
 $('cmdRun').textContent='python neurons/miner.py --netuid '+nus+' \\\n  --subtensor.chain_endpoint '+CHAIN_ENDPOINT+' \\\n  --wallet.name w --wallet.hotkey h \\\n  --axon.port 8191';
 $('netNote').innerHTML=nu!=null?'NETUID: <b>'+esc(nu)+'</b>':'NETUID: <b>TBA (registration pending)</b>. Replace <code>&lt;NETUID&gt;</code> once the subnet is registered. Until then the validator runs in dry mode with local test miners.';
 $('repoLink').href=REPO_URL}

// ------------------------------------------------------------------ events
$('rlist').addEventListener('click',e=>{const b=e.target.closest('.rrow');if(b)openRound(b.dataset.id)});
$('mt').addEventListener('click',e=>{const tr=e.target.closest('tr[data-uid]');if(tr)setSel(+tr.dataset.uid)});
$('mt').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){const tr=e.target.closest('tr[data-uid]');if(tr){e.preventDefault();setSel(+tr.dataset.uid)}}});
$('legend').addEventListener('click',e=>{const b=e.target.closest('button[data-uid]');if(b)setSel(+b.dataset.uid)});
document.querySelectorAll('.copy').forEach(b=>b.addEventListener('click',async()=>{const t=$(b.dataset.copy).textContent;
 try{await navigator.clipboard.writeText(t);b.textContent='Copied'}catch(e){const r=document.createRange();r.selectNodeContents($(b.dataset.copy));const s=getSelection();s.removeAllRanges();s.addRange(r);b.textContent='Selected'}
 setTimeout(()=>b.textContent='Copy',1500)}));
$('bPlay').addEventListener('click',()=>{if(!miners.length)return;playT=0;playing=true;applyProgress();setPlayLabel()});
$('bFollow').addEventListener('click',e=>{follow=!follow;e.currentTarget.setAttribute('aria-pressed',String(follow));if(follow&&!playing&&miners.length){playT=0;playing=true;applyProgress();setPlayLabel()}});
$('bTop').addEventListener('click',e=>{isTop=!isTop;e.currentTarget.setAttribute('aria-pressed',String(isTop));if(!round)return;if(isTop)topView();else frame()});
$('bOrbit').addEventListener('click',e=>{ctr.autoRotate=!ctr.autoRotate;ctr.autoRotateSpeed=.6;e.currentTarget.setAttribute('aria-pressed',String(ctr.autoRotate))});
$('bSun').addEventListener('click',e=>{setSky(skyMode==='day'?'dusk':'day');e.currentTarget.setAttribute('aria-pressed',String(skyMode==='dusk'))});
window.addEventListener('hashchange',()=>{const m=location.hash.match(/round=([^&]+)/);if(m){const id=decodeURIComponent(m[1]);if(id!==curId)openRound(id,{noHash:true})}});
function size(){const w=view.clientWidth,h=view.clientHeight;if(!w||!h)return;renderer.setSize(w,h);cam.aspect=w/h;cam.updateProjectionMatrix()}
new ResizeObserver(size).observe(view);

// ------------------------------------------------------------------ render loop
const v3=new THREE.Vector3(),fwd=new THREE.Vector3(),rgt=new THREE.Vector3();let last=performance.now(),clock=0;
function loop(now){requestAnimationFrame(loop);const dt=Math.min(.1,(now-last)/1000);last=now;clock+=dt;
 for(const mm of miners)for(const k of['route','glow','xray'])mm.mats[k].uniforms.uT.value=clock;
 if(goalRing){const s=1+.12*Math.sin(clock*3);goalRing.scale.set(s,s,s)}
 for(const mm of miners)mm.drone.userData.rot.forEach((r,i)=>r.rotation.y+=dt*40*(i%2?1:-1));
 if(playing){playT+=dt*6;if(playT>=playMax){playT=playMax;playing=false;setPlayLabel()}applyProgress();
  if(follow&&miners.length){const mm=miners.find(x=>x.uid===selUid)||miners[0],p=mm.drone.position,n=mm.pts.length-1,f=Math.max(0,Math.min(1,(playT-3)/mm.T))*n,i=Math.min(n-1,Math.floor(f)),q=mm.pts[i];
   const dir=p.clone().sub(q);dir.y=0;if(dir.lengthSq()<1e-4)dir.set(-.6,0,-.8);dir.normalize();
   const want=p.clone().addScaledVector(dir,-110).add(new THREE.Vector3(0,70,0));ctr.target.lerp(p,.1);cam.position.lerp(want,.04);camGoal=null}}
 if(camGoal){ctr.target.lerp(camGoal.target,.08);cam.position.lerp(camGoal.pos,.08);if(cam.position.distanceTo(camGoal.pos)<1)camGoal=null}
 ctr.update();renderer.render(scene,cam);
 // compass (north + wind) in screen space
 cam.getWorldDirection(fwd);fwd.y=0;if(fwd.lengthSq()<1e-6){fwd.set(0,0,-1).applyQuaternion(cam.quaternion);fwd.y=0}fwd.normalize();rgt.setFromMatrixColumn(cam.matrixWorld,0);rgt.y=0;rgt.normalize();
 const ang=(wx,wz)=>Math.atan2(wx*rgt.x+wz*rgt.z,wx*fwd.x+wz*fwd.z)*180/Math.PI;
 $('cmp').style.transform='rotate('+ang(0,-1).toFixed(1)+'deg)';
 $('arr').style.transform='rotate('+(ang(windV[0],-windV[1])-ang(0,-1)).toFixed(1)+'deg)';
 const w=view.clientWidth,h=view.clientHeight,placed=[];
 for(const l of labels){v3.copy(l.pos).project(cam);const vis=v3.z<1&&Math.abs(v3.x)<1.05&&Math.abs(v3.y)<1.05;l.el.style.display=vis?'':'none';if(!vis)continue;
  let x=(v3.x+1)/2*w,y=(1-v3.y)/2*h;const bw=l.el.offsetWidth||100;
  for(let k=0;k<6;k++){const hit=placed.find(p=>Math.abs(p[0]-x)<(p[2]+bw)/2&&Math.abs(p[1]-y)<24);if(!hit)break;y=hit[1]-26}
  placed.push([x,y,bw]);l.el.style.left=x+'px';l.el.style.top=y+'px'}}

// ------------------------------------------------------------------ boot
async function boot(){
 setSky('day');size();renderRunCommands();requestAnimationFrame(loop);
 await refresh(true);
 const m=location.hash.match(/round=([^&]+)/);
 let id=m?decodeURIComponent(m[1]):(list[0]&&list[0].round_id);
 if(id)await openRound(id,{noHash:!m&&false});else setLoading('No rounds yet.');
 setInterval(()=>{refresh(false)},REFRESH_MS);
 window.__planner={scene,cam,ctr,openRound,get round(){return round},get miners(){return miners},get demo(){return demo}}}
boot().catch(e=>{setError('Startup error: '+e.message);console.error(e)});
})();
