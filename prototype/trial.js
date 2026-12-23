const assert=require('node:assert/strict')
const fs=require('node:fs')
const vm=require('node:vm')
const html=fs.readFileSync('index.html','utf8')
const elements={}
const canvas=new Proxy({}, {get:()=>()=>{}})
for(const [,id] of html.matchAll(/id="(\w+)"/g))
 elements[id]={style:{},value:0,add(){},getContext:()=>canvas}
const scope={document:{getElementById:id=>elements[id]},Option:class {},clearInterval(){},setInterval:()=>1}
vm.runInNewContext(fs.readFileSync('model.js','utf8')+'\n'+html.split('<script>')[1].split('</script>')[0],scope)
const e=elements
e.run.onclick()
assert.equal(e.status.textContent,'归巢中')
e.run.onclick()
e.learn.onclick()
assert.equal(e.turn.textContent,'直行')
for(let i=0;i<10;i++)e.step.onclick()
assert.equal(e.turn.textContent,'直行')
assert.ok(+e.dist.textContent.split(' ')[1]>3)
e.learn.onclick()
console.log('Controls and untrained baseline passed')
vm.runInNewContext(`
for(let i=0;i<12;i++)for(const s of [-1,1]){
 const t=i*tau/12
 const q={x:3*Math.cos(t),y:3*Math.sin(t),a:t+s*tau/4}
 let j=0
 while(Math.hypot(q.x,q.y)>.43&&j++<220){
 const obs=perceive(q.x,q.y,q.a)
 assert.equal(new Set(obs.active).size,50)
 advance(q,obs)
 }
 assert.ok(Math.hypot(q.x,q.y)<=.43)
}
`,Object.assign(scope,{assert}))
console.log('24/24 homing trials passed')
