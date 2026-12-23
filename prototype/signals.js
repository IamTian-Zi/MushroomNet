// 运行 node signals.js。与网页共用编码器和左右记忆。
const assert = require('node:assert/strict')
const {camera, encode, clearMemory, remember, readMemory, train} = require('./model')

// 从网页的起点 01 观察。只把视觉特征交给网络。
const {pn} = camera(3, 0, Math.PI / 2)
const active = encode(pn)
assert.equal(new Set(active).size, 50)
train()
const {left, right} = readMemory(active)
console.log(pn.length, '个输入 → 5000 个 KC → 50 个活跃 KC，前五名', active.slice(0, 5))
console.log('起点 01 的左右命中数', Math.round(left * 50), Math.round(right * 50),
            '，右减左', (right - left).toFixed(2))

// 人为构造完全相同的视觉输入，改变左右标签次数，隔离写入规则的影响。
// 对照组保留每个 KC 的次数。只在这个相同输入的实验中解读为经验频率。
function repeatView(nLeft, nRight) {
  clearMemory()
  const counts = [new Uint32Array(5000), new Uint32Array(5000)]
  for (const [side, n] of [nLeft, nRight].entries()) {
    for (let i = 0; i < n; i++) {
      remember(active, side)
      for (const k of active) counts[side][k]++
    }
  }
  const {left, right} = readMemory(active)
  const [l, r] = counts.map(row => active.reduce((sum, k) => sum + row[k], 0))
  assert.equal(left, Number(nLeft > 0))
  assert.equal(right, Number(nRight > 0))
  return {左次数:nLeft, 右次数:nRight, 左熟悉度:left, 右熟悉度:right,
          右减左:right-left, 计数版左频率:l+r ? l/(l+r) : '无样本'}
}
console.table([[0,0], [1,0], [99,1], [50,50], [1,99]].map(pair => repeatView(...pair)))
