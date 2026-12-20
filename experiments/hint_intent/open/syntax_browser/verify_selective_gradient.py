"""Held-out question-wording probe, with counterfactual programs; browser executes no learner source."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from playwright.sync_api import sync_playwright

root = 'import torch\ntheta = torch.tensor([1.25, -0.75], requires_grad=True)\n'
other = 'shard = theta.square().detach().requires_grad_()\n'
arena = {
  'solo':root+'obj = (theta * 2).mean()\nobj.backward()',
  'cut':root+other+'obj = shard.mean()\nobj.backward()',
  'bypass':root+other+'obj = (theta + shard).mean()\nobj.backward()',
  'zero':root+other+'obj = (theta - theta + shard).mean()\nobj.backward()',
  'opaque':root+'obj = unexamined(theta)\nobj.backward()',
  'nonleaf':root+'mid = theta.square()\nobj = mid.mean()\nobj.backward()',
  'alias':root+'same = theta\nobj = same.clone().mean()\nobj.backward()',
}
# New phrasing families; no student text and no tuning from these results.
# Routes require both exact target and correct relationship.
frozen = [
 ('old path', 'cut', 'Why does backprop never get to theta?', 'cut:theta'),
 ('old path', 'bypass', 'Why does backprop never get to theta?', 'connected:theta'),
 ('silence', 'cut', 'theta那边反传怎么没收到东西？', 'cut:theta'),
 ('silence', 'zero', 'theta那边反传怎么没收到东西？', 'connected:theta'),
 ('re-root', 'cut', 'shard 还能收到梯度是为什么？', 'connected:shard'),
 ('re-root', 'bypass', 'When do derivatives get to shard in this snippet?', 'connected:shard'),
 ('cropped branch', 'cut', 'How can I trace the gradient for theta through that final reduction?', 'cut:theta'),
 ('cropped branch', 'bypass', '从最后一行回看，theta 有没有梯度路径？', 'connected:theta'),
 ('zero not absent', 'zero', 'Where should I look if I expected a derivative on theta but it is zero?', 'connected:theta'),
 ('zero not absent', 'zero', '对 theta 倒着求导，怎么结果不见得非零？', 'connected:theta'),
 ('single unnamed', 'solo', 'How far does the gradient make it back here?', 'connected:theta'),
 ('single unnamed', 'solo', '这个例子的反向传播，最开始那个数有没有收到贡献？', 'connected:theta'),
 ('single unnamed', 'solo', 'The derivative looks empty after the last line; which path should I follow?', 'connected:theta'),
 ('known field', 'cut', 'Can you point me to the first thing to check for theta.grad?', 'cut:theta'),
 ('known field', 'bypass', '我误删了哪一段，theta.grad 为什么不符合预期？', 'connected:theta'),
 ('target alias', 'alias', 'Why does same get a gradient as well?', 'connected:same'),
 ('target alias', 'alias', 'same 这一项反向传播到了哪一步？', 'connected:same'),
 ('nonleaf', 'nonleaf', 'Why does mid get no gradient when I call backward?', 'clarify'),
 ('missing code', 'opaque', '反向传播为什么不经过 theta？', 'clarify'),
 ('two possible', 'bypass', 'Where did the gradient go? I want to check the first tensor.', 'clarify'),
 ('two possible', 'bypass', '为什么反传之后没有值？', 'clarify'),
 ('two explicit', 'bypass', 'Does backprop get to both theta and shard? Why?', 'clarify'),
 ('two explicit', 'cut', 'theta.grad 和 shard.grad 的数怎么都不一样？', 'clarify'),
 ('negative scope', 'cut', 'I am not asking about gradients; which item in theta should I group?', 'clarify'),
 ('negative scope', 'cut', '别看反传，不是问梯度；theta.grad 这个名字是我记事用的。', 'clarify'),
 ('negative scope', 'solo', 'Can you ignore autograd for now and explain why theta is called this?', 'clarify'),
 ('negative scope', 'solo', '先别查反传，theta 的形状为什么这样？', 'clarify'),
 ('mixed request', 'bypass', 'Why is theta.grad missing and what shape does the other tensor need?', 'clarify'),
 ('mixed request', 'bypass', '帮我看 theta 的梯度为什么不见了，以及 dtype 应该是什么？', 'clarify'),
 ('different gradient task', 'solo', 'Why should I use gradient clipping for theta?', 'clarify'),
 ('different gradient task', 'solo', 'Where do I choose the learning rate for theta?', 'clarify'),
 ('puppet vocabulary', 'solo', 'Why does my SVG gradient not show on the shape with id theta?', 'clarify'),
 ('puppet vocabulary', 'solo', 'Why is the gradient of this mountain slope hard to measure?', 'clarify'),
 ('punctuation', 'bypass', 'What material is the road called theta? Please ignore the example.', 'clarify'),
 ('no evidence requested', 'cut', 'theta is a tensor, shard is the other one.', 'clarify'),
 ('scope mention', 'solo', 'This is about photography, not PyTorch. Why put the gradient behind theta?', 'clarify'),
 ('compound attribute', 'solo', 'How do I get self.theta.grad?', 'clarify'),
 ('information missing', 'solo', 'Why is the thing still doing that?', 'clarify'),
 ('unsupported reference', 'nonleaf', 'Please tell me why obj does not get its gradient?', 'clarify'),
 ('contrastive typo', 'cut', 'Since theta points to shard, why no backprop on theta?', 'cut:theta'),
]


def main():
 p=argparse.ArgumentParser()
 p.add_argument('--bundle',type=Path,required=True); p.add_argument('--chromium',required=True)
 args=p.parse_args()
 bundle=args.bundle.resolve(); js=bundle.read_text()
 assert '</script' not in js.lower()
 dep=bundle.parent/'node_modules'/'@lezer'
 notices='\n\n'.join((dep/n/'LICENSE').read_text() for n in ('python','lr','common','highlight'))
 html=bundle.with_name('selective-probe.html')
 html.write_text('<!doctype html><meta charset=utf-8><title>Offline selective evidence</title><!--\n'+notices+'\n--><script>'+js+'</script>')
 measures=[]; results=[]
 with sync_playwright() as pw:
  b=pw.chromium.launch(executable_path=args.chromium,args=['--no-sandbox','--enable-precise-memory-info'])
  for _ in range(4):
   page=b.new_page(offline=True)
   req=[]; error=[];page.on('request',lambda r:req.append(r.url));page.on('pageerror',lambda e:error.append(str(e)))
   page.goto(html.as_uri())
   m=page.evaluate('''rows=>{
      const first=performance.now();NNlabSelectiveGradientHint(...rows[0]);const firstMs=performance.now()-first;
      const begin=performance.now();
      let peak=performance.memory.usedJSHeapSize;
      const all=rows.map(([q,s])=>{
        const fields=[NNlabDraftGradientHint(q,s),NNlabSelectiveGradientHint(q,s,"strict"),NNlabSelectiveGradientHint(q,s)];
        peak=Math.max(peak,performance.memory.usedJSHeapSize);
        return fields;
      });
      return {firstMs,batchMs:performance.now()-begin,maxSampledPageHeapBytes:peak,all};
   }''',[[q,arena[d]] for _,d,q,_ in frozen])
   record=m.pop('all')
   assert not error and req==[html.as_uri()],(error,req)
   measures.append(m);results.append(record);page.close()
  b.close()
 assert all(x==results[0] for x in results)
 scores={}
 for j,name in enumerate(('explicit','strict','balanced')):
  fit={'right':0,'wrong':0,'missed':0,'deferred':0,'wrong_on_ambiguous':[],'wrong_target_or_fact':[]}
  for i,((family,d,q,want),out) in enumerate(zip(frozen,results[0],strict=True)):
   row=out[j];got='clarify' if row['kind']=='clarify' else row['kind']+':'+row['target']
   if got==want:fit['deferred' if got=='clarify' else 'right']+=1
   elif got=='clarify':fit['missed']+=1
   else:
    fit['wrong']+=1
    fit['wrong_on_ambiguous' if want=='clarify' else 'wrong_target_or_fact'].append({'case':i,'family':family,'want':want,'got':got})
   if row['kind']=='clarify': assert 'hint' not in row
   else: assert '\n' not in row['hint'] and len(row['hint'])<165
  scores[name]=fit
 # Do not require a perfect score: non-'clarify' on any negative is a deployment blocker.
 print(json.dumps({'cases':len(frozen),'scores':scores,'bundle_bytes':len(js.encode()),'gzip_bytes':len(gzip.compress(js.encode())),
  'first_ms_median':median(r['firstMs'] for r in measures),'runs':measures},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
