import fs from 'node:fs';
import vm from 'node:vm';

const [file, cases] = process.argv.slice(2);
const page=fs.readFileSync(file,'utf8');
const from=page.indexOf('const hintRules='), to=page.indexOf('function initHints(',from);
if(from<0||to<from)throw new Error('No hint rules');
const ctx={};
vm.runInNewContext(page.slice(from,to),ctx,{timeout:1000});
const out={};
for(const line of fs.readFileSync(cases,'utf8').trim().split('\n')){
  const [group,expect,q]=line.split('\t');
  const got=ctx.DLHint.decide(q,'','').key||'abstain';
  const s=out[group]??={right:0,wrong:0,abstain:0};
  if(got==='abstain'){s.abstain++;if(expect===got)s.right++;}
  else if(expect===got)s.right++;
  else s.wrong++;
  if(got!==expect)console.log({group,expect,got,q});
}
console.log(JSON.stringify(out));
