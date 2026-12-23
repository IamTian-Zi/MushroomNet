// A schematic, not a cell-by-cell trace. Draw the dense field once at display resolution.
(() => {
  const canvas = document.getElementById('brain');
  const ctx = canvas.getContext('2d');
  const pause = document.getElementById('motion');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const plate = document.createElement('canvas'), ink = plate.getContext('2d');
  const TAU = Math.PI * 2, {sin,cos,pow} = Math;
  let w,h,scale,pixelRatio, visible=true,paused=reduce.matches,frame=0;
  let time=0,last=0,px=0,py=0,tx=0,ty=0,burst=-10;
  let particles=[],pulses=[];
  let state=123;
  const random=()=>((state=Math.imul(1664525,state)+1013904223>>>0)/4294967296);
  const noise=()=>random()+random()+random()-1.5;
  const jade=[105,248,191], aqua=[63,207,193], gold=[255,176,96], ivory=[253,246,190];
  const css=(color,alpha)=>'rgba('+color+','+Math.min(1,Math.max(0,alpha))+')';
  function point(c,x,y,r,col,alpha){
    c.fillStyle=css(col,alpha);c.beginPath();c.arc(x,y,r,0,TAU);c.fill();
  }
  function glow(c,x,y,r,col,alpha){
    const g=c.createRadialGradient(x,y,0,x,y,r);
    g.addColorStop(0,css(col,alpha));g.addColorStop(.38,css(col,alpha*.42));g.addColorStop(1,css(col,0));
    c.fillStyle=g;c.fillRect(x-r,y-r,r*2,r*2);
  }
  function filament(c,points,color,opacity,weight){
    c.beginPath();c.moveTo(...points[0]);for(let i=1;i<points.length;i++)c.lineTo(...points[i]);
    c.strokeStyle=css(color,opacity);c.lineWidth=weight;c.stroke();
  }
  function scatter(path,count,spread,col,alpha,r){
    for(let j=0;j<count;j++){
      const [x,y]=path[Math.floor(random()*path.length)];
      point(ink,x+noise()*spread,y+noise()*spread,.23+random()**3*r,col,alpha*(.32+random()));
    }
  }
  // Frontal honeybee schematic. x is measured from the midline in each hemisphere.
  function compose(){
    state=444; particles=[];pulses=[];
    plate.width=canvas.width;plate.height=canvas.height;
    ink.setTransform(scale,0,0,scale,w/2-320*scale,h/2-275*scale);
    ink.globalCompositeOperation='lighter';
    glow(ink,320,249,280,jade,.045);
    for(let k=0;k<1100;k++){
      const x=320+noise()*350,y=270+noise()*264;
      const col=random()<.85?jade:gold;
      point(ink,x,y,.22+random()**4,col,random()*.36);
      if(k<85)particles.push([x,y,random()*TAU,col,random()]);
    }
    for(const side of [-1,1]){
      const P=(x,y)=>[320+side*x,y];
      const curve=(a,b,c,d,n=52)=>Array.from({length:n+1},(_,i)=>{
        const t=i/n,s=1-t;
        return P(...[0,1].map(k=>a[k]*s**3+3*b[k]*t*s*s+3*c[k]*t*t*s+d[k]*t**3));
      });
      function strokes(path,col,bright=.55,width=3){
        filament(ink,path,col,bright,.78);
        scatter(path,path.length*3,width,col,bright*.9,.94);
        scatter(path,path.length*1.6,width*3,col,bright*.46,.76);
      }
      function ellipse(cx,cy,u,v,angle=0){
        return Array.from({length:101},(_,i)=>{
          const t=i*TAU/100;
          return P(cx+cos(angle)*u*cos(t)-sin(angle)*v*sin(t),cy+sin(angle)*u*cos(t)+cos(angle)*v*sin(t));
        });
      }
      // Translucent head capsule, sensory hairs and mandibles.
      const outline=curve([0,116],[54,102],[140,98],[208,134])
        .concat(curve([208,134],[316,183],[244,336],[136,410]))
        .concat(curve([136,410],[107,452],[52,467],[0,469]));
      strokes(outline,jade,.42,4);
      for(let j=0;j<520;j++){
        const i=random()*(outline.length-2)|0;
        const [x,y]=outline[i],a=noise()*.58+(i/outline.length)*3.15-1.65;
        const r=3+random()**2*14;
        filament(ink,[[x,y],[x+side*r*cos(a),y+r*sin(a)]],jade,.06+random()*.18,.57);
      }
      for(let j=0;j<32;j++){
        const f=(j+.5)/32;
        const a=curve([0,111+f*9],[170*f,92],[210*f,318],[97*f,409]);
        const b=curve([0,284+f*170],[66,273+f*167],[102+f*19,314+f*78],[144+f*12,327+f*38]);
        for(const p of [a,b]){filament(ink,p,aqua,.08,.61);scatter(p,32,9,jade,.18,.9)}
      }
      for(let j=0;j<36;j++){
        const z=j/35;
        const jaw=curve([126-31*z,403-8*z],[109,457+22*z],[38,491-48*z],[-10,480-29*z]);
        filament(ink,jaw,jade,j===0?.55:.07,.72);
        scatter(jaw,23,4,jade,.22,.7);
      }
      strokes(curve([0,428],[44,426],[85,441],[110,403]),jade,.31,2);
      strokes(curve([103,402],[96,366],[90,359],[71,322]),aqua,.32,2);
      // Hexagonal facets follow the curved surface of the compound eye.
      const eye=(u,v)=>P(201+u*64*(1+.16*v)-v*35-22*v*v,245+v*127+u*13);
      const rim=Array.from({length:161},(_,i)=>eye(cos(i*TAU/160),sin(i*TAU/160)));
      strokes(rim,jade,.64,3);
      glow(ink,...P(210,223),112,aqua,.13);
      for(let j=-20;j<=20;j++)for(let i=-12;i<=12;i++){
        const u=(i+.5*(j&1))*.103,v=j*.047;
        if(u*u+v*v>1)continue;
        const x=sin(u*1.39)/.985,y=sin(v*1.39)/.985;
        const rr=Math.sqrt(x*x+y*y);
        if(rr>1.01)continue;
        const coords=eye(x,y);
        const poly=Array.from({length:7},(_,k)=>{
          const a=(k+.5)*TAU/6;
          return eye(sin((u+.055*cos(a))*1.39)/.985,sin((v+.028*sin(a))*1.39)/.985);
        });
        const sparkle=Math.exp(-8*((x-.32)**2+(y+.52)**2));
        filament(ink,poly,jade,.14+.26*rr+.27*sparkle,.64);
        point(ink,...coords,.5+random()*.8,jade,.18+random()*.48+.35*sparkle);
        if(random()<.07)glow(ink,...coords,6,jade,.2);
      }
      // Optic neuropils and a fan of fine visual afferents.
      for(let j=0;j<112;j++){
        const v=random()*2-1;
        const path=curve([190+noise()*15,233+v*86],[169,238+60*v],[135,240+v*22],[117+noise()*18,253+v*44]);
        filament(ink,path,jade,.065+random()*.1,.55);
        scatter(path,16,6,aqua,.45,.86);
        if(j%17===0){
          const p=path.at(-1);
          pulses.push({path:path.concat(curve([Math.abs(p[0]-320),p[1]],[98,252],[143,210],[114,179])),phase:random(),col:jade});
        }
      }
      for(let i=0;i<48;i++){
        const phi=i*TAU/48;
        const path=ellipse(88+6*sin(phi),329+2*cos(phi),36+noise()*7,33+sin(phi)*10,.35);
        filament(ink,path,aqua,.042,.65);
        scatter(path,28,4,jade,.29,1);
      }
      // Two calyces per side. Fibres converge, then branch into vertical and medial lobes.
      glow(ink,...P(84,192),106,gold,.16);
      for(const center of [46,118]){
        const outer=center>80, yc=outer?177:162;
        const cup=(a,t)=>{
          const rad=(outer?37:31)*(.21+.79*Math.sqrt(1-t*t));
          return P(center+rad*cos(a)+(84-center)*t**3*.34,
            yc+rad*.34*sin(a)+t*47+cos(a)*(outer?6:-6)*(1-t));
        };
        for(let j=0;j<86;j++){
          const a=j/86*TAU;
          const path=Array.from({length:29},(_,k)=>cup(a,k/28));
          const [x,y]=path.at(-1),spread=random()-.5;
          path.push(...curve([Math.abs(x-320),y],[84+spread*21,222],[86+spread*16,234],[85+spread*22,268],31));
          const branch=j%2?curve([85+spread*22,268],[65,279+spread*18],[40,277+spread*23],[12+noise()*5,274+spread*22],22)
            :curve([85+spread*22,268],[70+spread*18,268],[63+spread*21,242],[61+spread*20,222+noise()*6],22);
          path.push(...branch);
          filament(ink,path,gold,.078+random()*.13,.63);
          scatter(path,22,4,gold,.35,.87);
          if(j%10===0)pulses.push({path,phase:random(),col:gold});
        }
        for(let k=0;k<17;k++){
          const pts=Array.from({length:65},(_,j)=>cup(j*TAU/64,k/17));
          filament(ink,pts,gold,k===0?.79:.13,.9);
          scatter(pts,35,3,gold,.47,.75);
        }
        for(let k=0;k<180;k++){
          const a=random()*TAU,r=Math.sqrt(random())*28;
          const q=P(center+r*cos(a),yc+r*.63*sin(a)-8);
          point(ink,...q,.6+random()**3*1.75,random()>.32?gold:ivory,.3+random()*.64);
          if(k%8===0)glow(ink,...q,7,gold,.25);
        }
      }
      // Paired, jointed antennae. Keep them visually separate from the highlighted tissue.
      const scape=curve([42,322],[90,292],[99,119],[138,63],92);
      const tip=curve([138,63],[159,29],[243,39],[280,111],118);
      for(const path of [scape,tip]){
        const r=path===scape?3.1:5.2;
        for(let i=0;i<path.length-1;i++){
          const [x,y]=path[i],dx=path[i+1][0]-x,dy=path[i+1][1]-y,d=Math.hypot(dx,dy);
          const u=dy*r/d,v=-dx*r/d;
          if(path===tip&&i%10<2)continue;
          filament(ink,[[x-u,y-v],[x+u,y+v]],jade,.36,.9);
          point(ink,x-u,y-v,.81,jade,.72);point(ink,x+u,y+v,.82,jade,.72);
        }
        scatter(path,180,6,jade,.29,.72);
      }
      strokes(ellipse(42,322,11,13,.5),jade,.59,2);
      for(let n=0;n<20;n++){
        const path=curve([0,310+n*3],[26,310+n*3],[47,284+n*2],[102,297+n*1.5]);
        filament(ink,path,jade,.06,.65);
      }
      for(let j=0;j<18;j++){
        const q=P(104+random()*118,152+random()*194);
        glow(ink,...q,9,jade,.4);point(ink,...q,1.5,ivory,.95);
      }
    }
    for(const [x,y] of [[299,125],[341,125],[320,140]]){
      point(ink,x,y,7.5,jade,.14);point(ink,x-2,y-2,2.4,ivory,.6);
      glow(ink,x,y,13,jade,.24);
    }
  }
  function render(){
    ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,w,h);
    const dx=px*10,dy=py*7+sin(time*.84)*2.4;
    ctx.drawImage(plate,Math.round(dx*scale),Math.round(dy*scale));
    ctx.setTransform(scale,0,0,scale,w/2+(dx-320)*scale,h/2+(dy-275)*scale);
    ctx.globalCompositeOperation='lighter';
    for(const [x,y,k,col,r] of particles){
      point(ctx,x+6*sin(time*.38+k)+px*11,y+10*cos(time*.44+k)+py*8,r+.25,col,.35+.28*cos(k+time));
    }
    const age=time-burst;
    for(const {path,phase,col} of pulses){
      const f=(time*.24+phase)%1;
      const signal=age/1.65-phase*.075;
      const t=age<1.8 ? (col===jade?signal*2.5:(signal-.39)*1.88):f;
      if(t<0||t>=1)continue;
      const s=t*(path.length-1),i=Math.floor(s);
      const x=path[i][0]+(s-i)*(path[i+1][0]-path[i][0]);
      const y=path[i][1]+(s-i)*(path[i+1][1]-path[i][1]);
      const alpha=Math.min(1,t*7,(1-t)*6);
      const tint=col;
      if(i>1)filament(ctx,path.slice(Math.max(0,i-5),i+1),tint,alpha*.63,1.3);
      glow(ctx,x,y,11,tint,.5*alpha);point(ctx,x,y,1.85,tint,.92*alpha);point(ctx,x,y,1,ivory,alpha);
    }
    ctx.globalCompositeOperation='source-over';
  }
  function resize(){
    pixelRatio=Math.min(2,window.devicePixelRatio||1);
    const rect=canvas.getBoundingClientRect();
    w=canvas.width=Math.max(1,Math.round(rect.width*pixelRatio));
    h=canvas.height=Math.max(1,Math.round(rect.height*pixelRatio));
    scale=Math.min(w/625,h/535);
    compose();render();
  }
  function loop(now){
    if(now-last>=32){
      time+=Math.min(.055,(now-last)*.001);last=now;
      px+=(tx-px)*.09;py+=(ty-py)*.09;render();
    }
    frame=requestAnimationFrame(loop);
  }
  function schedule(){
    cancelAnimationFrame(frame);
    if(!paused && visible && !document.hidden)frame=requestAnimationFrame(loop);
    pause.setAttribute('aria-pressed',String(paused));
    pause.querySelector('path').setAttribute('d',paused?'M7 4 19 12 7 20Z':'M8 5v14M16 5v14');
  }
  pause.onclick=()=>{paused=!paused;schedule()};
  canvas.addEventListener('pointermove',e=>{
    tx=(e.offsetX/canvas.clientWidth-.5)*2;ty=(e.offsetY/canvas.clientHeight-.5)*2;
  });
  canvas.addEventListener('pointerleave',()=>{tx=ty=0});
  canvas.addEventListener('click',()=>{if(!paused)burst=time});
  reduce.addEventListener('change',()=>{paused=reduce.matches;schedule()});
  document.addEventListener('visibilitychange',schedule);
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;schedule()}).observe(canvas);
  new ResizeObserver(resize).observe(canvas);
})();
