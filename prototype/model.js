/* x right, y down. Angles clockwise in radians. */
const tau=2*Math.PI, landmarks=[
 [-5,-4,1.2,3.7],[-1,-5,.7,2.2],[3,-4,1.4,4.2],[5,-1,.9,2.6],
 [4,3,1.3,3], [.8,5,.8,4],[-3,4,1.1,2],[-5,.6,.7,3.2]
]
let seed=123
function random(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296}
const wiring=Uint16Array.from({length:5000*10},()=>Math.floor(random()*750))
const weights=[new Uint8Array(5000),new Uint8Array(5000)]
function clearMemory(){weights.forEach(w=>w.fill(1))}
clearMemory()
function camera(x,y,a){
 const raw=new Float32Array(32*32),blur=new Float32Array(1024),pn=new Float32Array(750)
 for(const [u,v,w,h] of landmarks){
  const d=Math.hypot(u-x,v-y),center=Math.atan2(v-y,u-x)-a
  for(let i=0;i<32;i++){
   const z=(i-15.5)*tau/32-center
   const b=Math.min(1,Math.max(0,.5+(Math.atan(w*.5/d)-Math.abs(Math.atan2(Math.sin(z),Math.cos(z))))*32/tau))
   for(let j=0;j<32;j++){
    const f=Math.min(1,Math.max(0,Math.min(j-15+16*(h-1)/d,16-j+16/d)))
    raw[j*32+i]=Math.max(raw[j*32+i],f*b)
   }
  }
 }
 for(let j=1;j<31;j++)for(let i=0;i<32;i++){
  let sum=0
  for(let t=-1;t<=1;t++)for(let s=-1;s<=1;s++)
   sum+=raw[(j+t)*32+(i+s+32)%32]*(s?1:2)*(t?1:2)
  blur[j*32+i]=sum/16
 }
 for(let j=3;j<28;j++)for(let i=1;i<31;i++){
  const k=j*32+i,p=blur
  const dx=p[k-31]+2*p[k+1]+p[k+33]-p[k-33]-2*p[k-1]-p[k+31]
  const dy=p[k+31]+2*p[k+32]+p[k+33]-p[k-33]-2*p[k-32]-p[k-31]
  pn[(j-3)*30+i-1]=Math.hypot(dx,dy)
 }
 return {raw,pn}
}
// 扩维：每个 KC 固定抽取 10 个视觉输入求和。10 是本演示的设置。
// 稀疏化：只保存得分最高的 50 个 KC 编号，按得分降序排列。
function encode(pn){
 const scores=new Float64Array(5000),active=[]
 for(let k=0;k<5000;k++){
  let sum=0
  for(let i=k*10;i<k*10+10;i++)sum+=pn[wiring[i]]
  scores[k]=sum
  if(active.length===50 && sum<=scores[active[49]])continue
  let j=active.length
  while(j && scores[active[j-1]]<scores[k])j--
  active.splice(j,0,k)
  if(active.length>50)active.pop()
 }
 return active
}

// 学习时才需要标签。0 表示巢在左边，1 表示在右边。
function remember(active,side){
 for(const k of active)weights[side][k]=0
}

// 每个活跃 KC 在每侧分别投票。权重为 0 表示该侧见过它。
function readMemory(active){
 const [left,right]=weights.map(w=>1-active.reduce((s,k)=>s+w[k],0)/active.length)
 return {left,right}
}

function perceive(x,y,a){
 const {raw,pn}=camera(x,y,a)
 const active=encode(pn)
 return {raw,pn,active,...readMemory(active)}
}
function train(){
 clearMemory()
 for(const r of [1,2.4])for(let i=0;i<48;i++)for(const side of [0,1]){
  const t=i*tau/48,a=t+(side?1:-1)*Math.PI/2
  const {pn}=camera(r*Math.cos(t),r*Math.sin(t),a)
  remember(encode(pn),side)
 }
}
function advance(p,f){
 p.a+=Math.max(-.33,Math.min(.33,(f.right-f.left)*1.5))
 p.x+=.09*Math.cos(p.a)
 p.y+=.09*Math.sin(p.a)
}
if(typeof module!=='undefined')module.exports={camera,encode,clearMemory,remember,readMemory,train}
