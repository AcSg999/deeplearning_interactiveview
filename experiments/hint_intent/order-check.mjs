import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

function read(path){
  const html=fs.readFileSync(path,'utf8'),start=html.indexOf('const hintRules='),end=html.indexOf('// Ordered original micro-examples.',start);
  assert(start>=0&&end>start);
  return vm.runInNewContext(html.slice(start,end)+
    ';[decideHint,decideCnnHint,decideResHint,decideDenseHint]',{},{timeout:1000});
}
const current=read(process.argv[2]??new URL('../../index.html',import.meta.url));
const old=process.argv[3]?read(process.argv[3]):null;
const sets=[
  {p:'张量形状',q:'父类',k:'shapes',other:'inherit',en:'tensor shape',defer:'the base class'},
  {p:'卷积核',q:'分类头',k:'kernel',other:'head',en:'the kernel size',defer:'the classifier'},
  {p:'捷径',q:'归一化',k:'skip',other:'bn',en:'the shortcut',defer:'BatchNorm'},
  {p:'拼接轴',q:'输入通道',k:'concat',other:'channels',en:'the concatenation axis',defer:'expected channels'}
];
const local={key:'syntax',line:8},ordered='按你指定的第一步';
let positive=0,comparison=0,uncovered=0,disambiguation=0,guards=0;
for(const [i,{p,q,k,other,en,defer}] of sets.entries()){
  const decide=current[i], prior=old?.[i];
  for(const s of [
    `先帮我查一下${p}，${q}晚点再说。`,
    `${q}回头再看；请先确认${p}。`,
    `Could you explain ${en}; ${defer} can wait?`,
    `Leave ${defer} for later. First check ${en}.`
  ]){
    const got=decide(s,'','',local);
    assert.equal(got.key,k,JSON.stringify({s,got}));
    assert.equal(got.why,ordered);
    assert(!got.diagnostic);
    if(prior&&!prior(s,'','',local).key)comparison++;
    assert.equal(decide(s,other,'',local).key,other);
    positive++;
  }
  for(const s of [`先看显存突然翻倍是什么原因，${q}暂且不展开再说。`,`Check why validation memory doubles; ${defer} can wait.`]){
    const got=decide(s,'','',local);
    assert(!got.key&&got.unresolved&&got.options?.length===0&&!got.diagnostic,JSON.stringify({s,got}));
    if(prior)assert.equal(prior(s,'','',local).key,other,'Baseline alone jumped to the deferred topic');
    uncovered++;
  }
  const activeOther=['初始化','池化','激活','输出顺序错'][i];
  const both=decide(`先检查${p}和${activeOther}，${q}稍后再处理。`,'','');
  assert(!both.key&&both.options?.length===2&&both.options.includes(k)&&!both.options.includes(other),JSON.stringify(both));
  disambiguation++;
  const bare=`${p}和${q}都没懂，我并没有决定先问哪一个。`, sel=decide(bare,'','');
  assert(!sel.key&&sel.options.includes(k)&&sel.options.includes(other));
  for(const s of [
    `“先查${p}，${q}再说”`, `print("先查${p}，${q}再说")`, `先不查${p}，${q}再说`,
    `先检查${p}还是${q}，明天再聊`, `先确认${p}，先查${q}`,
    `先查${p}，如果有时间${q}再说`,
    `先查${p}，${q}再说\nTraceback (most recent call last):\nRuntimeError: fixture`,
    `先查${p}${'x'.repeat(251)}，${q}再说`, `First check not ${en}; ${defer} can wait.`
  ]){
    const got=decide(s,'','');
    assert(got.why!==ordered,s);
    if(prior)assert.equal(JSON.stringify(got),JSON.stringify(prior(s,'','')),s);
    guards++;
  }
  assert(decide(`${p}弄不清楚，先别提示。`,'','',local).paused);
}
console.log({positive,previouslyClarified:old?comparison:null,uncovered,disambiguation,guards});
