import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

const page=fs.readFileSync(new URL('../../index.html',import.meta.url),'utf8');
const start=page.indexOf('const hintRules=');
const end=page.indexOf('// Ordered original micro-examples.',start);
assert(start>=0&&end>start);
const context={};
vm.runInNewContext(page.slice(start,end)+
  ';globalThis.audit={mlp:[decideHint,hintRules],cnn:[decideCnnHint,cnnHints],resnet:[decideResHint,resHints],densenet:[decideDenseHint,denseHints]};',
  context,{timeout:1000});

const cases={
 mlp:[
  ['Which base class should the whole model derive from?','inherit'],
  ['输入输出维度怎么分？','shapes'],
  ['别讲整个答案','choice'],
  ['不要解释导入','choice'],
  ['I am not asking about the tensor shape.','choice'],
  ['导入搞不清楚，类和方法怎么分也搞不清楚','choice'],
  ['不是问梯度，而是我不知道该继承哪个基类。','inherit'],
  ['明天有晚班车吗','choice']
 ],
 cnn:[
  ['When should I average over the two spatial axes?','pool'],
  ['训练完为什么梯度没变化','gradients'],
  ['不要解释池化','choice'],
  ["Please don't explain the activation.",'choice'],
  ['卷积核该多大，分类头又放哪里？','choice'],
  ['不是问分类头，而是想弄清空间平均。','pool'],
  ['明天有没有大风','choice']
 ],
 resnet:[
  ['Would the identity connection still use the original input?','skip'],
  ['逐元素相加时遇到广播怎么办','merge'],
  ['不必解释 BatchNorm','choice'],
  ['Do not discuss the shortcut.','choice'],
  ['怎么设置 padding，另外相加的对齐又是什么？','choice'],
  ['不是问卷积核，而是想搞清楚恒等捷径。','skip'],
  ['That was an interesting article.','choice']
 ],
 densenet:[
  ['cat 沿哪个轴才能把两组并在一起','concat'],
  ['第二个核的 in_channels 填什么？','channels'],
  ['原始特征去哪里了','preserve'],
  ['不用讲 ReLU','choice'],
  ['I am not asking about gradients.','choice'],
  ['想问拼接轴，也不明白旧特征为什么没保留。','choice'],
  ['不是问拼接轴，而是输出顺序怎么核对？','preserve'],
  ['Please recommend a lunch place.','choice']
 ],
};

const report={};
const errors=[];
for(const [model,[decide,rules]] of Object.entries(context.audit)){
  let right=0;
  for(const [q,goal] of cases[model]){
    const result=decide(q,'','');
    if((result.key??'choice')!==goal)errors.push({model,q,goal,got:result.key??'choice'});
    else if(!result.key&&(!result.options?.length||!result.options.every(k=>Object.hasOwn(rules,k))))errors.push({model,q,goal,got:'no useful choices'});
    else right++;
  }
  for(const [key,{steps}] of Object.entries(rules)){
    assert.equal(steps.length,3,key);
    assert(steps.every(t=>t.length>12&&!/(?:\bclass \w+|\bdef forward|return self\.|<pre>|.+\n.+)/.test(t)),key);
    assert.equal(decide('市区天气怎么样',key,'').key,key);
    assert.equal(decide('为什么报错？','','',{key,line:4}).diagnostic.line,4);
    assert.equal(decide('不是问这个','','',{key,line:4}).diagnostic,undefined);
  }
  report[model]={right,total:cases[model].length,topics:Object.keys(rules).length};
}
console.log(JSON.stringify({report,errors},null,2));
assert.equal(errors.length,0,'Do not silently auto-route mixed or unsupported cases.');

const observed=vm.runInNewContext('observeHintDraft',context);
const starter=[
  'class DenseBlock(nn.Module):','    def __init__(self):','        # placeholder',
  '        pass','    def forward(self, x):','        # trace the first step','        pass'
].join('\n');
assert.equal(observed(starter).line,7);
assert.match(observed(starter).message,/forward.*只有 pass/);
assert.match(observed(starter.replace(/        pass$/,'        return x')).message,/原样/);
assert.equal(observed(starter.replace('DenseBlock','Unrelated')),null);
const nonStarter=starter.replace(/        pass(?=$|\n)/g,'        return x.relu()');
assert.equal(observed(nonStarter),null,'Do not claim the model is correct without evidence.');
const shadow='def forward(self, x):\n    pass\n'+nonStarter+'\nclass Dummy:\n    def forward(self, x):\n        pass\n';
assert.equal(observed(shadow),null,'Ignore identically named methods outside the expected class.');
console.log('Unmatched fallback recognizes narrow starter facts only.');
