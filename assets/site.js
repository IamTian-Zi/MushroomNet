(() => {
'use strict';
const $ = id => document.getElementById(id);
const all = s => [...document.querySelectorAll(s)];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const tr = (en, zh) => document.documentElement.lang === 'zh-CN' ? zh : en;
const mark = (buttons, idx) => buttons.forEach((button, i) => button.setAttribute('aria-pressed',String(i === idx)));
function enter(el) {
  if (!reduced.matches) el.animate([{opacity:.25,transform:'translateY(6px)'},{opacity:1,transform:'none'}], {duration:320,easing:'ease-out'});
}
function showMenu(open) {
  $('menu').setAttribute('aria-expanded', String(open));
  $('nav').classList.toggle('open',open);
}
$('menu').onclick = () => showMenu(!$('nav').classList.contains('open'));
document.addEventListener('click', e => { if (!e.target.closest('#menu')) showMenu(false); });
document.addEventListener('keydown',e=>{ if (e.key==='Escape') showMenu(false); });
const navLinks=all('nav a');
function highlight(){
  const active=navLinks.filter(a=>$(a.hash.slice(1)).getBoundingClientRect().top<=innerHeight*.4).pop();
  const bottom=window.scrollY+innerHeight>=document.documentElement.scrollHeight-5;
  navLinks.forEach(a=>a.classList.toggle('active',bottom?a===navLinks.at(-1):a===active));
}
window.addEventListener('scroll',highlight,{passive:true});
highlight();
const sections=all('.reveal');
if ('IntersectionObserver' in window && !reduced.matches){
  const io=new IntersectionObserver(entries=>entries.forEach(e=>{
    if(e.isIntersecting){ e.target.classList.remove('waiting');io.unobserve(e.target); }
  }),{rootMargin:'0px 0px -5% 0px'});
  sections.forEach(el=>{if(el.getBoundingClientRect().top>innerHeight)el.classList.add('waiting');io.observe(el)});
}
let metric=0,corrected=false,trained=true,codeIndex=0;
const metricButtons=all('#metrics button');
const values=[
 [55.2885,382.2812,'ms',1],
 [33.32421875,303.6796875,'MiB',1],
 [995/10.8,979/10.8,'%',2],
 [30.6,20.2,'µs',1],
 [146.484375,37.5390625,'KiB',1]
];
function chart(i){
  metric=i;
  mark(metricButtons,i);
  const [a,b,unit,digits]=values[i];
  const cap=unit==='%'?100:Math.max(a,b);
  all('.track i').forEach((bar,k)=>{
    const x=k===0?a:b;
    bar.style.transform='scaleX('+(x/cap)+')';
    all('.series strong')[k].textContent=x.toFixed(digits)+(unit==='%'?'':' ')+unit;
  });
  const [label,delta,info]=[
    [tr('One pass · lower is better','一轮训练 · 越低越好'),tr('6.9× faster','训练提速 6.9 倍'),tr('MushroomNet writes a label to selected cells. The MLP computes gradients and takes an SGD step after each image. Both make 1,437 updates.','MushroomNet 直接给选中的细胞写入类别，MLP 每张图都计算梯度并执行一次 SGD。两者都更新了 1,437 次。')],
    [tr('Process working set · lower is better','进程工作集 · 越低越好'),tr('89% less RAM','进程内存低 89%'),tr('The CPU path loads NumPy and the native core. These measurements include the runtime, input data and libraries after timing. They are not peak memory.','CPU 路径只加载 NumPy 和原生核心。这里测的是计时后的进程内存，包含运行时、输入数据和依赖库，不代表峰值内存。')],
    [tr('Top-1 · higher is better','Top-1 · 越高越好'),tr('+1.48 points','高 1.48 个百分点'),tr('995 vs. 979 correct predictions across 1,080 held-out cases. This small gap depends on the splits, optimizer and one-pass budget. Ties count by first index.','在 1,080 次测试中分别答对 995 次和 979 次。差距受数据划分、优化器和单轮训练限制影响，最高分并列时按最小类别编号判断。')],
    [tr('Median per image · lower is better','单图中位延迟 · 越低越好'),tr('MLP wins here','MLP 推理更快'),tr('The small dense MLP is faster on prepared inputs. MushroomNet responds in 30.6 µs at the median. The 95th percentiles are 52.9 µs and 37.5 µs respectively.','在预处理好的输入上，小型全连接网络更快。MushroomNet 的中位延迟为 30.6 微秒。两者的 P95 分别为 52.9 和 37.5 微秒。')],
    [tr('Persistent arrays · lower is better','模型数组 · 越低越好'),tr('Smaller MLP weights','MLP 参数更小'),tr('The MLP has fewer parameter bytes. MushroomNet stores 100,000 bytes of wiring and 50,000 of binary associations. Without groups or replay, this stays fixed as examples arrive.','MLP 参数占用更少。MushroomNet 分配 100,000 字节给连接索引，50,000 字节给二值关联。不分组、不回放时，样本增多也不会扩大这两块数组。')]
  ][i];
  $('measure').textContent=label;
  $('delta').textContent=delta;
  $('delta').style.color=i>=3?'var(--copper)':'var(--mint)';
  $('insight').textContent=info;
  enter($('insight').parentElement);
}
metricButtons.forEach((el,i)=>el.onclick=()=>chart(i));

// The fixed wiring example in docs/API.en.md. Each cell reads one input.
function memory(){
  const grid=$('grid');
  if(!grid.children.length)for(let n=0;n<36;n++)grid.append(document.createElement(n<9||n%9===0?'span':'i'));
  const labels=['',tr('Query','查询'),tr('Class A','类别 A'),tr('Class B','类别 B')];
  const rows=[[],[0,2,6],[0,2,5],corrected?[1,3,6,0,2]:[1,3,6]];
  [...grid.children].forEach((el,i)=>{
    const r=Math.floor(i/9), c=i%9-1;
    if(c<0){el.className='label';el.textContent=labels[r]}
    else if(r===0)el.textContent=c;
    else {
      const lit=rows[r].includes(c);
      el.className=(lit?'lit ':'')+['','query','a','b'][r]+(r===3&&corrected&&[0,2].includes(c)?' extra':'');
      el.setAttribute('aria-label',labels[r]+' '+c+' '+Number(lit));
    }
  });
  $('overlap').textContent=corrected
    ?tr('A matches 2/3. B now matches 3/3. One labeled write changes the winner to B.','A 命中 2/3，B 命中 3/3。写入一次带 B 标签的查询后，预测改为 B。')
    :tr('A matches 2/3 active cells. B matches 1/3. The strongest response is A.','A 命中 2/3 个活跃细胞，B 命中 1/3。当前预测为 A。');
  $('correct').lastElementChild.textContent=corrected?tr('Forget this correction','撤回这次纠错'):tr('Teach this query as B','把本次查询标为 B');
  $('correct').firstElementChild.style.transform=corrected?'rotate(180deg)':'';
}
$('correct').onclick=()=>{corrected=!corrected;memory();enter($('overlap'))};
const map=$('map');
function svg(tag,attrs){
  const el=document.createElementNS(map.namespaceURI,tag);
  Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));
  map.append(el); return el;
}
let flightTick=0;
function flight(on,animate=true){
  cancelAnimationFrame(flightTick);
  trained=on;
  mark([$('trained'),$('empty')],on?0:1);
  const routes=homing.routes.filter(row=>row[0]===on);
  const scale=on?51:8, max=Math.max(...routes.map(row=>row[3]));
  const arrived=routes.filter(r=>Math.hypot(...r[4].at(-1))<=homing.radius).length;
  $('arrivals').textContent=arrived+' / '+routes.length;
  $('description').textContent=on
    ?tr('After 192 training frames, all 24 trials reached the nest. The median flight took 35 steps.','学习 192 帧后，24 组试验全部归巢，中位数为 35 步。')
    :tr('With the same wiring and no training, the controller flew straight for 220 steps on every trial. The plot zooms out to fit.','使用相同的连接但不训练，所有试验都直飞 220 步。轨迹图已缩小以显示全程。');
  $('range').textContent=tr('Radius ','半径 ')+(on?'3.5':'22.5');
  map.replaceChildren();
  for(let r=45;r<=180;r+=45)svg('circle',{r,fill:'none',stroke:'#416659','stroke-dasharray':'2 5'});
  for(let i=0;i<6;i++){
    const a=i*Math.PI/6,x=180*Math.cos(a),y=180*Math.sin(a);
    svg('line',{x1:x,x2:-x,y1:y,y2:-y,stroke:'#244337'});
  }
  svg('circle',{r:homing.radius*scale,stroke:'#ffbd84',fill:'#ffbd8433'});
  svg('circle',{r:3,fill:'#ffc08f'});
  const paths=routes.map(([,start,dir,steps,path])=>{
    const color=dir>0?'#a4ffd3':'#60c9c1';
    const points=path.map(([x,y])=>[x*scale,y*scale]);
    const route=svg('polyline',{points:points.join(' '),fill:'none',stroke:color,'stroke-linejoin':'round','stroke-width':1.65,'stroke-opacity':.84,pathLength:1,'stroke-dasharray':'1 1'});
    svg('circle',{cx:points[0][0],cy:points[0][1],r:3.1,fill:'#fffdf4'});
    const tip=svg('circle',{r:2.3,fill:color});
    return {steps,route,points,tip};
  });
  const startTime=performance.now();
  function tick(t){
    const progress=animate&&!reduced.matches?Math.min(1,Math.max(0,(t-startTime)/2300)):1;
    paths.forEach(({steps,route,points,tip})=>{
      const fraction=Math.min(1,progress*max/steps);
      route.style.strokeDashoffset=1-fraction;
      const pos=(points.length-1)*fraction,idx=Math.floor(pos),a=points[idx],b=points[idx+1]||a;
      tip.setAttribute('cx',a[0]+(b[0]-a[0])*(pos-idx));
      tip.setAttribute('cy',a[1]+(b[1]-a[1])*(pos-idx));
    });
    if(progress<1)flightTick=requestAnimationFrame(tick);
  }
  tick(startTime);
}
$('trained').onclick=()=>flight(true);
$('empty').onclick=()=>flight(false);
$('replay').onclick=()=>flight(trained);
if('IntersectionObserver' in window){
  const playOnce=new IntersectionObserver(entries=>{
    if(entries.some(e=>e.isIntersecting)){flight(trained);playOnce.disconnect()}
  },{threshold:.32});playOnce.observe(map);
}
const codeButtons=all('#code-tabs button');
function code(i){
  codeIndex=i;mark(codeButtons,i);
  $('python').hidden=i!==1;$('terminal').hidden=i!==0;
  $('code-note').textContent=i?tr('Teach one association and read the two class scores.','写入一条关联，读取两个类别的分数。'):tr('Open mn-demo/report.html to inspect the flight paths.','打开 mn-demo/report.html 查看归巢轨迹。');
}
codeButtons.forEach((b,i)=>b.onclick=()=>{code(i);enter($(i?'python':'terminal'))});
let timer;
async function copy(value,source){
  try{
    await navigator.clipboard.writeText(value);
    $('toast').textContent=tr('Copied to clipboard','已复制到剪贴板');
  }catch{
    const range=document.createRange();range.selectNodeContents(source);
    const selection=getSelection();selection.removeAllRanges();selection.addRange(range);
    $('toast').textContent=tr('Selected · Copy manually','已选中，请手动复制');
  }
  $('toast').classList.add('on');clearTimeout(timer);timer=setTimeout(()=>$('toast').classList.remove('on'),2000);
}
const cmd=document.querySelector('.command');
cmd.onclick=()=>copy(cmd.dataset.copy,cmd.querySelector('code'));
$('copy-code').onclick=()=>{const block=$(codeIndex?'python':'terminal');copy(block.textContent,block)};
function render(){
  chart(metric);memory();flight(trained,false);code(codeIndex);
  document.title=tr('MushroomNet · Online learning without backpropagation','MushroomNet · 无需反向传播的在线学习');
  document.querySelector('[data-doc]').href='https://github.com/IamTian-Zi/MushroomNet/blob/main/docs/'+tr('API.en.md','API.md');
}
$('language').onclick=()=>{
  document.documentElement.lang=tr('zh-CN','en');
  try{localStorage.setItem('mn-language',document.documentElement.lang)}catch{}
  render();enter(document.querySelector('.intro'));
};
render();
})();
