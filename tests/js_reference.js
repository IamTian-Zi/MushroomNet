// Read the original projection and record the actual frames used by train().
// The instrumentation lives in a private VM, leaving the reference unchanged.
const fs = require('node:fs')
const vm = require('node:vm')
const source = fs.readFileSync(require.resolve('./model.js'), 'utf8')
const reference = vm.runInNewContext(source + `
  const frames = []
  const originalEncode = encode, originalRemember = remember
  const snapshot = () => weights.map(row => Array.from(row))
  let firstWeights
  encode = pn => {
    const active = originalEncode(pn)
    frames.push({x: Array.from(pn), active})
    return active
  }
  remember = (active, side) => {
    const frame = frames[frames.length - 1]
    frame.side = side
    frame.before = readMemory(active)
    originalRemember(active, side)
    frame.after = readMemory(active)
    if (frames.length === 1) firstWeights = snapshot()
  }
  train()
  encode = originalEncode
  remember = originalRemember
  const routes = []
  for (let i = 0; i < 12; i++) for (const tangent of [-1, 1]) {
    const t = i * tau / 12
    const p = {x: 3*Math.cos(t), y: 3*Math.sin(t), a: t + tangent*tau/4}
    const path = [[p.x, p.y]]
    while (Math.hypot(p.x, p.y) > .43 && path.length <= 220) {
      advance(p, perceive(p.x, p.y, p.a))
      path.push([p.x, p.y])
    }
    routes.push({start: i + 1, tangent, path})
  }
  const {pn} = camera(3, 0, Math.PI / 2)
  const active = originalEncode(pn)
  const {left, right} = readMemory(active)
  ;({wiring: Array.from(wiring), frames, routes, firstWeights, weights: snapshot(),
     query: {x: Array.from(pn), active, scores: [left, right]}})
`)
process.stdout.write(JSON.stringify(reference))
