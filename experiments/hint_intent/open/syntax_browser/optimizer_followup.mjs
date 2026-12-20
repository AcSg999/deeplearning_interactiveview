/** Research only: conservative source evidence and a one-turn anchor.
 * Does not run any draft, persist student text, or change index.html.
 */
import {parser} from "@lezer/python";
const ident="[A-Za-z_][A-Za-z0-9_]*";
const optOut=/别.{0,5}(?:提示|问)|不要.{0,5}(?:提示|回答)|不问|不是问|\b(?:not asking|don't give|do not give|hold off|no (?:more )?hints?)\b/i;
const follow=/^(?:(?:那(?:么)?|如果|好)[，,\s]*)*(?:(?:只(?:看|检查)(?:一个|一项)(?:值|东西)?)[，,\s]*)?(?:(?:下一步|第一步|我先|先|我)(?:我|要|该|只)*(?:先)?(?:看|检查|对比|比较)(?:哪个|什么|哪一项)(?:值)?|(?:what|which(?: value| thing| one)?) (?:should|do) i (?:check|compare|look at)(?: first| next)?)[？?.!。\s]*$/i;
function clarify(reason){return {kind:"clarify",reason}}
const topRoots=node=>{
  const children=[];for(let n=node.firstChild;n;n=n.nextSibling)if(n.name!=="Comment")children.push(n);
  return children;
};
const lineRef=/第\s*(\d+)\s*行|\bline\s+(\d+)\b/gi;
function matches(text,pattern){return text.match(new RegExp("^"+pattern+"$"))}

export function optimizerEvidence(source){
  if(typeof source!=="string"||source.length>12000)return null;
  const tree=parser.parse(source);
  let err=false;
  tree.iterate({enter(n){if(n.type.isError)err=true}});
  const nodes=topRoots(tree.topNode);
  const kinds=["ImportStatement","ImportStatement","AssignStatement","AssignStatement","AssignStatement","ExpressionStatement","ExpressionStatement"];
  if(err||nodes.length!==kinds.length||nodes.some((n,i)=>n.name!==kinds[i]))return null;
  const text=nodes.map(n=>source.slice(n.from,n.to).replace(/\s+/g,""));
  const line=i=>source.slice(0,nodes[i].from).split(/\r\n|[\r\n]/).length;
  if(nodes.some((_,i)=>i&&line(i)<=line(i-1)))return null;
  const importTorch=matches(text[0],"importtorch(?:as("+ident+"))?");
  const importNN=matches(text[1],"fromtorchimportnn(?:as("+ident+"))?");
  if(!importTorch||!importNN)return null;
  const T=importTorch[1]??"torch",N=importNN[1]??"nn";
  const model=matches(text[2],"("+ident+")="+N+"\\.Linear\\(1,1,bias=False\\)")?.[1];
  if(!model||model===T||model===N||T===N)return null;
  const capSgd="("+ident+")="+T+"\\.optim\\.SGD\\("+model+"\\.parameters\\(\\),lr=(?:0?\\.[0-9]+|[1-9][0-9]*(?:\\.[0-9]*)?)\\)";
  const replacement=model+"\\.weight="+N+"\\.Parameter\\("+T+"\\.tensor\\(\\[\\[-?[0-9]+(?:\\.[0-9]+)?\\]\\]\\)\\)";
  let opt=matches(text[3],capSgd)?.[1],optIndex=3,paramIndex=4;
  if(!opt){opt=matches(text[4],capSgd)?.[1];optIndex=4;paramIndex=3}
  if(!opt||[model,T,N].includes(opt)||!matches(text[paramIndex],replacement))return null;
  if(text[5]!==model+"("+T+".ones(1,1)).sum().backward()"||text[6]!==opt+".step()")return null;
  return {kind:optIndex<paramIndex?"stale":"bound",model,opt,optLine:line(optIndex),paramLine:line(paramIndex),stepLine:line(6)};
}

// The caller invalidates the slot on any editor input and any lesson
// transition, even when the moved bytes or lesson are restored afterwards.
export function oneEvidenceTurn(){
  let saved=null;
  function clear(){saved=null}
  function ask(question,source,scope){
    const e=saved;saved=null;
    if(typeof question!=="string"||question.length>600||optOut.test(question))return clarify("opt-out-or-empty");
    const q=question.trim();
    if(follow.test(q)){
      if(!e||e.scope!==scope||e.source!==source)return clarify("no-current-anchor");
      const {model,opt}=e.value;
      return e.value.kind==="stale"?
        {kind:"compare-object",hint:"只核对一个事实：优化器参数组里的那项，和当前 "+model+".weight 是不是同一个对象。不用先比较它们的数值。"}:
        {kind:"compare-value",hint:"只记同一个 "+model+".weight 在 "+opt+".step() 紧邻前后的值。先确认它是否真的没变。"};
    }
    const target=/参数|权重|\b(?:weight|parameters?)\b/i;
    const stall=/没(?:有)?(?:动|变|更新)|不变|不动|未更新|unchanged|stays? (?:the same|unchanged)|does(?:n't| not) (?:move|change|update)/i;
    const step=/\bstep\b|优化器|(?:训练|反传)后/i;
    if(!target.test(q)||!stall.test(q)||!step.test(q)||/\b(?:kernel|shape|dtype|channel|memory)\b|形状|卷积|显存/.test(q))return clarify("confirm-this-is-the-step");
    const proof=optimizerEvidence(source);
    if(!proof)return clarify("ask-for-optimizer-creation-and-step");
    const refs=[...q.matchAll(lineRef)].map(m=>Number(m[1]??m[2]));
    if(refs.length>1||refs.some(n=>![proof.optLine,proof.paramLine,proof.stepLine].includes(n)))return clarify("which-line-and-weight");
    saved={value:proof,source,scope};
    return {...proof,hint:proof.kind==="stale"?
      "第 "+proof.optLine+" 行读取参数，随后第 "+proof.paramLine+" 行才新建这个权重。先区分优化器当时拿到的对象和前向在用的对象。":
      "第 "+proof.paramLine+" 行的新权重先存在，优化器在第 "+proof.optLine+" 行才读取参数。先核对 step 是否真的让这个权重保持原值。"};
  }
  return Object.freeze({clear,ask});
}
globalThis.NNlabOptimizerTurns=Object.freeze({optimizerEvidence,oneEvidenceTurn});
