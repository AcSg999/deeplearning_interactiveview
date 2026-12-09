/** Prototype only: interpret a small straight-line, typed slice, never execute a learner draft. */
import {parser} from "@lezer/python";
import {terminalBackward} from "./syntax_probe.mjs";

function children(node) {
  const out=[];
  for(let c=node?.firstChild;c;c=c.nextSibling) if(c.name!=="Comment") out.push(c);
  return out;
}
const identifier=/^[A-Za-z_][A-Za-z_0-9]*$/;
const numeric=/^(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/;
const blank=(rank=0,count=1)=>({rank,count,tensor:false,live:new Set(),cuts:new Map(),leaf:null,fresh:false});
const span=(source,node)=>({line:source.slice(0,node.from).split(/\r\n|[\r\n]/).length,from:node.from,to:node.to});
const blocked=reason=>({kind:"clarify",reason});

function readGradientGraph(source) {
  const anchor=terminalBackward(source);
  if(!anchor)return blocked("find-one-terminal-backward");
  const statements=children(parser.parse(source).topNode);
  if(statements.length>120)return blocked("shorter-draft");
  const env=new Map(),imports=new Set();
  const raw=n=>n?source.slice(n.from,n.to):"";
  const name=n=>n?.name==="VariableName"&&identifier.test(raw(n))?raw(n):null;
  const pieces=n=>children(n).filter(c=>![",","(",")","[","]"].includes(c.name));
  function decimal(node) {
    if(node?.name==="Number"&&numeric.test(raw(node))&&Number.isFinite(Number(raw(node))))return raw(node);
    const [op,n,extra]=children(node);
    if(node?.name==="UnaryExpression"&&!extra&&["+","-"].includes(raw(op))&&n?.name==="Number")return decimal(n);
    return null;
  }
  function read(node,depth=0) {
    if(!node||depth>35)return null;
    const next=n=>read(n,depth+1),p=children(node);
    if(name(node))return env.get(name(node))??null;
    if(decimal(node)!==null)return blank();
    if(node.name==="ParenthesizedExpression")return p.length===3?next(p[1]):null;
    if(node.name==="BinaryExpression"&&p.length===3&&["+","-","*"].includes(raw(p[1]))) {
      const a=next(p[0]),b=next(p[2]);
      if(!a||!b||a.fresh||b.fresh||(!a.tensor&&!b.tensor)||(a.rank&&b.rank&&a.count!==b.count))return null;
      return {rank:Math.max(a.rank,b.rank),count:Math.max(a.count,b.count),tensor:true,leaf:null,fresh:false,
        live:new Set([...a.live,...b.live]),cuts:new Map([...b.cuts,...a.cuts])};
    }
    if(node.name!=="CallExpression"||p.length!==2||p[0].name!=="MemberExpression"||p[1].name!=="ArgList")return null;
    const [obj,dot,prop,more]=children(p[0]),op=raw(prop),args=pieces(p[1]);
    if(more||dot?.name!=="."||prop?.name!=="PropertyName")return null;
    if(imports.has(name(obj))&&op==="tensor"){
      // Match the full token sequence: argument lists outside this restricted signature defer.
      const [arg,comma,kw,eq,yes]=children(p[1]).slice(1,-1);
      if(children(p[1]).length!==7||comma?.name!==","||name(kw)!=="requires_grad"||raw(eq)!=="="||raw(yes)!=="True")return null;
      const array=arg?.name==="ArrayExpression", literals=(array?pieces(arg):[arg]).map(decimal);
      if(!literals.length||literals.length>128||literals.some(v=>v===null)||!literals.some(v=>/[.eE]/.test(v)))return null;
      return {...blank(array?1:0,literals.length),tensor:true,fresh:true};
    }
    if(args.length)return null;
    const v=next(obj);
    if(!v?.tensor||v.fresh)return null;
    if(op==="detach"){
      const cuts=new Map(v.cuts);
      for(const leaf of v.live)cuts.set(leaf,span(source,prop));
      return {...v,live:new Set(),cuts,leaf:null,detached:true};
    }
    if(op==="requires_grad_"){
      const f=children(children(obj)[0]);
      // Only a literal chained .detach().requires_grad_(): a named receiver might be shared.
      if(!v.detached||obj.name!=="CallExpression"||raw(f[2])!=="detach")return null;
      return {...v,fresh:true,detached:false};
    }
    if(["clone","square","sum","mean"].includes(op)){
      const reduce=op==="sum"||op==="mean";
      return {...v,rank:reduce?0:v.rank,count:reduce?1:v.count,leaf:null,detached:false};
    }
    return null;
  }
  for(const st of statements.slice(0,-1)){
    const p=children(st);
    if(st.name==="ImportStatement"){
      const a=p.length===2?"torch":p.length===4&&raw(p[2])==="as"?name(p[3]):null;
      if(raw(p[0])!=="import"||name(p[1])!=="torch"||!a||imports.has(a)||env.has(a))return blocked("unproven-import");
      imports.add(a);continue;
    }
    const vname=name(p[0]);
    if(p.length!==3||st.name!=="AssignStatement"||!vname||raw(p[1])!=="="||imports.has(vname)||env.has(vname))
      return blocked("non-local-or-reassigned");
    let v=read(p[2]);
    if(!v)return blocked("unproven-expression");
    if(v.fresh)v={...v,fresh:false,leaf:vname,live:new Set([vname]),newRoot:!!v.cuts.size};
    env.set(vname,v);
  }
  const y=env.get(anchor.receiver);
  if(!y?.tensor||y.rank)return blocked("show-scalar-loss-and-leaf");
  if(!y.live.size)return blocked("backward-has-no-live-leaf");
  return {env,anchor,y};
}

function tensorEvidence(model,target) {
  if(model.kind==="clarify")return model;
  const {env,anchor,y}=model,t=env.get(target);
  if(!t?.tensor||!t.leaf)return blocked("show-scalar-loss-and-leaf");
  const barrier=y.cuts.get(t.leaf);
  const stillConnected=y.live.has(t.leaf);
  if(!stillConnected&&!barrier)return blocked("target-not-traced");
  const observed={target,loss:anchor.receiver,backwardLine:anchor.line};
  if(stillConnected)return {...observed,kind:"connected",sideCutLine:barrier?.line??null,newRoot:!!t.newRoot};
  return {...observed,kind:"cut",barrier};
}

export function graphEvidence(source,target) {
  if(typeof target!=="string" || !identifier.test(target))return blocked("name-a-tensor");
  return tensorEvidence(readGradientGraph(source),target);
}

// Deliberately separate request grounding from program evidence. The first
// trial handles explicit tensor references; unnamed or multi-focus requests defer.
export function draftGradientHint(question,source){
  if(typeof question!=="string"||question.length>1500||/不是问(?:梯度|反传)|不问梯度|\b(?:not asking about|ignore) (?:the )?(?:grad|backprop)/i.test(question))
    return blocked("confirm-gradient-focus");
  const names=[...new Set([...question.matchAll(/(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z_0-9]*)\.grad(?![A-Za-z0-9_])/g)].map(m=>m[1]))];
  if(names.length!==1)return blocked("name-a-tensor");
  return evidenceHint(graphEvidence(source,names[0]));
}

function evidenceHint(result){
  const t=result.target,l=result.loss;
  if(result.kind==="cut")return {...result,hint:"从第 "+result.backwardLine+" 行的 "+l+" 沿数据来源回查：到第 "+result.barrier.line+" 行 detach 时，通向 "+t+" 的梯度路径断开了。先确认你要看的确实是旧张量的 .grad。"};
  if(result.kind==="connected")return {...result,hint:result.newRoot?"第 "+result.backwardLine+" 行的 "+l+" 连到 "+t+"，但它是重新开启梯度的新叶子。先区分新叶子的 .grad 和断开前张量的 .grad。":
    result.sideCutLine?"第 "+result.sideCutLine+" 行 detach 只切断它所在的分支。沿 "+l+" 的另一条输入支路找 "+t+"，先别只检查遇到 detach 的那一路。":
    "从第 "+result.backwardLine+" 行的 "+l+" 仍能追到 "+t+"。先区分 .grad 是没生成，还是生成了但数值恰好为 0。"};
  return result;
}
// Selective study: don't make a code diagnosis merely from a gradient-like word.
// Two independent language signals plus a single provable code target are required.
const negativeFocus=/不是.{0,6}(问|说|聊).{0,6}(梯度|反传|反向传播)|不问.{0,4}(梯度|反传)|先别.{0,4}(管|看|查).{0,4}(梯度|反传)|\b(?:ignore|not asking about|not about) (?:the )?(?:grad|backprop|backward)/i;
const crossTask=/形状|维度|数据类型|学习率|梯度裁剪|显存|训练慢|张量大小|\b(?:dtype|shape|dimension|learning rate|clip(?:ping)?|memory usage|CUDA|syntax|optimizer)\b/i;
const topic=/反向传播|反传|梯度|反向求导|倒着求导|\b(?:grad(?:ient)?s?|backprop(?:agation|agated)?|backward|derivative|autograd)\b/i;
const seekCause=/断|为何|为什么|怎么|哪步|哪一|有没有|没收到|没往回|传不到|拿不到|找不到|没了|没算|没有|看不懂|\b(?:why|where|which|how|missing|disappear(?:ed|s)?|didn't|doesn't|isn't|never|none|no|gets?|expect(?:ed)?|receives?|empty|zero|trace)\b/i;
const unrelated=/\b(?:SVG|CSS|photography|hiking|recipe|weather forecast|nabla sign|slope of a hill)\b|菜谱|天气预报|渐变色/i;
const explicit=/(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z_0-9]*)\.grad(?![A-Za-z0-9_])/g;
const qualified=/[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*\.grad\b/;
const words=/[A-Za-z_][A-Za-z_0-9]*/g;

export function selectiveGradientHint(question,source,policy="balanced"){
  if(typeof question!=="string"||question.length>1500||!question.trim())return blocked("describe-the-symptom");
  // No semantic guessing for explicit negative scope, competing tasks or qualified object attributes.
  if(negativeFocus.test(question)||crossTask.test(question)||unrelated.test(question))return blocked("pick-one-symptom");
  if(qualified.test(question))return blocked("show-a-local-tensor");
  const named=[...new Set([...question.matchAll(explicit)].map(m=>m[1]))];
  if(named.length>1)return blocked("choose-one-tensor");
  if(named.length===1)return draftGradientHint(question,source);
  if(!topic.test(question)||!seekCause.test(question))return blocked("confirm-gradient-focus");
  const model=readGradientGraph(source);
  if(model.kind==="clarify")return {...model,question:"能指出是哪一个张量，以及最后对哪一个损失调用 backward 吗？"};
  const chosen=[...new Set([...question.matchAll(words)].map(m=>m[0]).filter(w=>model.env.has(w)))];
  // Mentions can include intermediate values; do not silently substitute another leaf.
  const groups=new Map();
  for(const n of chosen){const root=model.env.get(n).leaf;if(root&&!groups.has(root))groups.set(root,n);}
  if(groups.size===1)return evidenceHint(tensorEvidence(model,[...groups.values()][0]));
  if(!groups.size&&chosen.length)return {...blocked("show-a-local-leaf"),question:"你是在看中间张量，还是要追它之前某个叶子张量的梯度？"};
  const allRoots=[...new Set([...model.env.values()].map(n=>n.leaf).filter(Boolean))];
  if(!groups.size&&allRoots.length===1&&policy==="balanced")
    return evidenceHint(tensorEvidence(model,allRoots[0]));
  const candidates=(groups.size?[...groups.values()]:allRoots).slice(0,3);
  return {...blocked("choose-one-tensor"),candidates,
    question:candidates.length>1?"先追哪一个张量的梯度："+candidates.join("、")+"？":"你想追哪一个张量的梯度？"};
}
globalThis.NNlabSelectiveGradientHint=selectiveGradientHint;

globalThis.NNlabGradientEvidence=graphEvidence;
globalThis.NNlabDraftGradientHint=draftGradientHint;
