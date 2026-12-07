import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

function extract(path) {
  const html=fs.readFileSync(path,'utf8'),start=html.indexOf('const hintRules='),end=html.indexOf('// Ordered original micro-examples.',start);
  assert(start>=0&&end>start);
  return vm.runInNewContext(html.slice(start,end)+
    ';[decideHint,decideCnnHint,decideResHint,decideDenseHint]',{},{timeout:1000});
}
const ready=extract(process.argv[2]??new URL('../../index.html',import.meta.url));
const prior=process.argv[3]?extract(process.argv[3]):null;
const cases=[
  ['nn 的导入还没弄明白，先不要显示提示。','先别提示，我要知道张量形状','shapes'],
  ['The base class part is confusing. Please hold off on the clues for now.','Please no hints about the base class?','inherit'],
  ['池化窗口我刚看懂一点；暂时别给我线索！','我不知道池化怎么用；我想要一点提示。','pool'],
  ['NCHW keeps throwing me off, no clues yet.','No clues about padding? Give me one about the channels.','channels'],
  ['The shortcut and projection are where I got stuck. Let me try on my own first.','我不是问 BatchNorm，而是想弄清楚捷径。','skip'],
  ['归一化遇到个问题，我打算先独立写一遍。','我先试了归一化，现在想问 BN 接哪一层。','bn'],
  ['拼接轴还不确定。先别再给我任何提示了。','不要解释归一化；现在我只想知道 cat 沿哪一个轴。','concat'],
  ['I may have the channel count wrong; don’t give me any clues right now.','I want to try with your help: how many channels do I need?','channels']
];
let corrected=0,declines=0;
for(let i=0;i<ready.length;i++){
  const decide=ready[i], [a,b]=cases.slice(2*i,2*i+2);
  for(const [pause,near,key] of [a,b]){
    const result=decide(pause,'','',{key,line:3});
    assert(result.paused&&result.options?.length===0&&!result.key&&!result.diagnostic, JSON.stringify({pause,result}));
    assert(!decide(near,'','').paused,near);
    assert.equal(decide(pause,key,'').key,key,'A deliberately selected topic takes priority');
    if(prior?.[i](pause,'','').key)corrected++;
    declines++;
  }
  const [pause,_,key]=a;
  for(const q of ['“'+pause+'”','print('+JSON.stringify(pause)+')',pause+'\n'+_,'x'.repeat(255)+'; '+pause])
    assert(!decide(q,'','').paused,q);
  assert(!decide('Do not give me any clues until I ask; what is the next layer?','','').paused);
  assert(!decide('My note says "no hints". Explain the relevant axis.','','').paused);
  assert(!decide('Can you explain the shape? Do not give me a clue about imports.','','').paused);
}
console.log({declines,previousWrongRoutes:prior?corrected:null,explicitAndNearCases:ready.length*2,quoteAndScopeControls:ready.length*7});
