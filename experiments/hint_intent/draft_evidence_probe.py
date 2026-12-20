"""Bounded, offline routing experiment: independent wording and code fixtures.

Parser never executes a draft. This study only covers two concrete examples of
what a user's current code can establish. All data are synthetic originals.
"""
import ast
import hashlib
import itertools
import json
import unicodedata
import torch
from torch import nn
from torch.nn import functional as F

# 0 needs a clarification; 1 detached path; 2 optimizer holds old instance.
TRAIN=(
 ("gradient",["grad is none on the input","why did gradients disappear here","反传之后怎么没梯度","梯度没有回到原来的张量","the backward signal is missing","怎么还是看不见导数","gradient path seems broken","有块地方不传梯度了"]),
 ("optimizer",["parameters stay put after step","step didn't change the weights","更新参数还是没动","为什么训练前后权重一样","model is not updating with this optimizer","优化器没有让权重变化","what weights does step update","参数对象明明训练了还原样"]),
 ("generic",["这个训练为什么没有效果","why hasn't learning started","模型训练怎么没有反应","help me find where to check this","跑完还没有看出来区别","could you identify a likely cause in this draft"]),
 ("unrelated",["what is the largest city in Japan","窗口字体怎么改","write a birthday note","我要做意面，需要哪些食材"]),
)
DEV=(
 ("gradient",["没有信号回去，不知道是在哪断掉的","will the backward pass get to this source"],False),
 ("optimizer",["调用更新后这个模型还是旧的状态","the weights of my current layer don't change"],False),
 ("generic",["这里看不出来哪里坏了","why isn't this training behaving properly"],False),
 ("unrelated",["can i use a darker theme","几点开门"],False),
)
TEST=(
 ("gradient",["更新方向拿不到，前面那份变量显示空的","the derivative never reaches my original value","回传到上游的时候变成空值了","the loss changes but the earlier tensor gets no derivative"],True),
 ("optimizer",["推了一步但真正拿去预测的那层一动不动","forward uses a layer whose coefficients are never nudged","换过模型实例以后数值就不更新了","the layer I call seems immune to the optimizer"],True),
 ("generic",["为什么重复跑了也不往前学","can you tell where the training stops being useful","这段结果不对，我也不确定先查哪","something is off in this example; what's one check"],True),
 ("unrelated",["可以推荐一双徒步鞋吗","how do I go back a page in a browser"],True),
)

def name(node):
    if isinstance(node,ast.Name):return node.id
    if isinstance(node,ast.Attribute):return ".".join([name(node.value),node.attr])
    return ""

def evidence(source):
    """Return actual evidence flags, or zero for unsupported/missing statements."""
    try: tree=ast.parse(source)
    except SyntaxError:return (0,0)
    versions={}; lineage={}; optim={}; n=0;forward=None; detached=False;stale=False
    for stmt in tree.body:
        if isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name):
            target=stmt.targets[0].id;val=stmt.value
            cf=name(val.func) if isinstance(val,ast.Call) else ""
            if cf in {"torch.nn.Linear","torch.nn.Conv2d"}:
                n+=1;versions[target]=n
            elif cf=="torch.optim.SGD" and val.args and isinstance(val.args[0],ast.Call) and isinstance(val.args[0].func,ast.Attribute):
                f=val.args[0].func
                if isinstance(f.value,ast.Name) and f.attr=="parameters":
                    optim[target]=versions.get(f.value.id)
            if cf in {"torch.ones","torch.full","torch.arange"}:
                lineage[target]="live" if any(k.arg=="requires_grad" and isinstance(k.value,ast.Constant) and k.value.value is True for k in val.keywords) else None
            elif isinstance(val,ast.Name):
                lineage[target]=lineage.get(val.id)
            elif cf.endswith(".detach") and isinstance(val.func,ast.Attribute) and isinstance(val.func.value,ast.Name):
                lineage[target]="cut" if lineage.get(val.func.value.id) in {"live","cut"} else None
            elif (cf.endswith(".clone") or cf.endswith(".sum") or cf.endswith(".mean")) and isinstance(val.func,ast.Attribute) and isinstance(val.func.value,ast.Name):
                lineage[target]=lineage.get(val.func.value.id)
            else:
                lineage.pop(target,None)
            if cf in versions:
                forward=versions[cf]
        elif isinstance(stmt,ast.Expr) and isinstance(stmt.value,ast.Call) and isinstance(stmt.value.func,ast.Attribute):
            f=stmt.value.func
            if isinstance(f.value,ast.Name) and f.attr=="backward":detached|=lineage.get(f.value.id)=="cut"
            if isinstance(f.value,ast.Name) and f.attr=="step":
                v=optim.get(f.value.id);stale|=forward is not None and v is not None and forward!=v
    return int(detached),int(stale)

def draft(d,o,index,variant):
    # Distinct symbol families and fixture shapes across splits, same gold semantics.
    pre,stem,cut,obj,op,out=(
      ("raw","lane","work","net","opt","score"),
      ("grid","block","pipe","stage","solver","res"),
      ("basis","active","tmp","mapper","stepper","value"),
    )[variant]
    init=[f"{pre} = torch.ones(2, requires_grad=True)",f"{pre} = torch.full((3,), 2., requires_grad=True)",f"{pre} = torch.ones((1, 4), requires_grad=True)"][variant]
    res=f"{init}\n{stem} = {pre}.{'detach' if d else 'clone'}()\n{cut} = {stem}\n{out} = {cut}.{'sum' if index%2 else 'mean'}()\n{out}.backward()\n"
    old=f"{obj} = torch.nn.Linear({variant+2}, 1)\n"
    new=f"{obj} = torch.nn.Linear({variant+2}, 1, bias=False)\n"
    bind=f"{op} = torch.optim.SGD({obj}.parameters(), lr=.1)\n"
    part=old+(bind+new if o else new+bind)+f"prediction = {obj}(sample)\n{op}.step()\n"
    # Also carry a distractor with detach which is not on the loss path.
    if index%3==0:res+=f"display_copy = {pre}.detach()\n"
    return res+part if index%2 else part+res

def label(kind,a,b):
    if kind=="gradient":return 1 if a else 0
    if kind=="optimizer":return 2 if b else 0
    if kind=="generic":return 1 if a and not b else 2 if b and not a else 0
    return 0

def batch_items(groups,variant):
    rows=[]
    for kind,lines,*_ in groups:
        for i,q in enumerate(lines):
            for a,b in itertools.product((0,1),repeat=2):
                src=draft(a,b,i,variant)
                features=evidence(src)
                assert features==(a,b),(src,features,a,b)
                rows.append((q,features,label(kind,a,b)))
    return rows

def grams(s):
    s=" ".join(unicodedata.normalize("NFKC",s).lower().split())
    return {s[i:i+n] for n in (2,3,4) for i in range(len(s)-n+1)}

def vectors(rows,tokens):
    gold=torch.tensor([y for q,e,y in rows])
    g=[grams(q) for q,e,y in rows]
    return torch.tensor([[int(t in l) for t in tokens] for l in g],dtype=torch.float32),torch.tensor([e for q,e,y in rows],dtype=torch.float32),gold

def summarize(p,y,threshold):
    v,k=p.max(1)
    pred=torch.where((v>=threshold)&k.ne(0),k,0)
    return {"grounded":int((pred.eq(y)&y.ne(0)).sum()),"wrong":int((pred.ne(y)&pred.ne(0)).sum()),
      "clarifies":int((pred.eq(0)&y.eq(0)).sum()),"missed":int((pred.eq(0)&y.ne(0)).sum())}

def run():
    torch.set_num_threads(1);tr,dev,test=batch_items(TRAIN,0),batch_items(DEV,1),batch_items(TEST,2)
    groups=lambda x:{g for g,e,y in x}
    assert not (groups(tr)&groups(dev) or groups(tr)&groups(test) or groups(dev)&groups(test))
    tok=sorted({t for q,_,_ in tr for t in grams(q)})
    x,features,yy=vectors(tr,tok)
    d,de,dy=vectors(dev,tok);t,te,ty=vectors(test,tok)
    out={}
    for seed,mode in itertools.product((101,131,157),("question","evidence","both")):
        torch.manual_seed(seed)
        def mix(x,e):
            if mode=="question":return torch.cat((x,e*0),1)
            if mode=="evidence":return torch.cat((x*0,e),1)
            return torch.cat((x,e),1)
        net=nn.Sequential(nn.Linear(len(tok)+2,24),nn.ReLU(),nn.Linear(24,3))
        opt=torch.optim.AdamW(net.parameters(),lr=.025,weight_decay=.05)
        weights=yy.bincount().float().reciprocal()
        for _ in range(100):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(mix(x,features)),yy,weight=weights).backward()
            opt.step()
        with torch.no_grad():
            dp=net(mix(d,de)).softmax(1)
            tp=net(mix(t,te)).softmax(1)
        def proof_only(p,e):
            # Do not issue unsupported hints even if the text head is confident.
            return torch.cat((p[:,:1],p[:,1:]*e),1)
        for constrained in (False,True):
            dv,tv=(proof_only(dp,de),proof_only(tp,te)) if constrained else (dp,tp)
            def grade(th):
                r=summarize(dv,dy,th)
                return (-r["wrong"],r["grounded"],r["clarifies"],th)
            th=max((.4,.5,.6,.7,.8,.9,.95,.98,1.01),key=grade)
            out[f"{seed}/{mode}/{int(constrained)}"]={"threshold":th,"dev":summarize(dv,dy,th),
                "test":summarize(tv,ty,th),"raw_test_diagnostic":summarize(tv,ty,0.)}
    print(json.dumps({"train":len(tr),"dev":len(dev),"test":len(test),
        "test_question_families":len(groups(test)),"test_answerable":int(ty.ne(0).sum()),
        "test_sha":hashlib.sha256(json.dumps(test,ensure_ascii=False).encode()).hexdigest(),"metrics":out},indent=2))
if __name__=="__main__":
    run()
