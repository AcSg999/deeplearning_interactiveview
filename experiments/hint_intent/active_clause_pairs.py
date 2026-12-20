"""Original matched in-domain contrast pairs; developer-only output."""
import hashlib
import itertools
import json
import torch
from torch.nn import functional as F
from scope_evidence_gate import Model, corpus, encode, policy, unpack, units, metric

# Each flips scope using a small edit. Topics stay present on BOTH sides.
# 0 means not asking for either available finding, including another valid topic.
PAIRS = {
    "train": [
        ("grad is empty, optimizer can wait",1,"grad is empty, but that can wait; why does optimizer still use the old net",2),
        ("what does detach break, leave optimizer alone",1,"what does detach break can wait, show why optimizer uses the old net",2),
        ("I can inspect the gradients later. is step touching the right weights",2,"I can inspect the weights later. are gradients getting back to input",1),
        ("梯度值得先查，参数的事情不急",1,"参数值得先查，梯度的事情不急",2),
        ("先看导数链，不要跳到权重问题",1,"先看权重问题，不要跳到导数链",2),
        ("我要检查是不是绑定了旧参数，梯度正常",2,"我不要检查是不是绑定了旧参数，梯度也先不说",0),
        ("don't review the optimizer yet; explain why grad is missing",1,"don't review optimizer or grad yet; explain max pooling",0),
        ("optimizer is mentioned but I want padding now",0,"padding can wait, why is the optimizer updating a different instance",2),
        ("我的问题不是梯度，是卷积核尺寸",0,"我的问题不是卷积核尺寸，是源头梯度为空",1),
        ("先别查这两处，我想弄懂激活函数",0,"先别查优化器，我想弄懂梯度为什么断在前面",1),
    ],
    "dev": [
        ("leave the weights as they are; trace the missing derivative",1,"leave the derivative aside; check why the optimizer is on the wrong weights",2),
        ("先分析导数没回到源变量，更新对象等等",1,"先分析更新对象是否用错，导数等等",2),
        ("optimizer and grad are not the question; I want to understand the shape",0,"shape is not the question; I want to know why grad stays None",1),
        ("我不问反传和优化器，是想明白损失的 reduction",0,"我不问 reduction 和反传，是想知道优化器管的是哪份参数",2),
    ],
    "test": [
        ("Why did these weights get left behind? The backwards path can wait.",2,"Why did the backwards path stop at this value? The weights can wait.",1),
        ("I need to understand broadcasting, not the optimizer or missing derivatives.",0,"I need to understand the missing derivative, not broadcasting or the optimizer.",1),
        ("A loss reshaping question, not a request to fix the optimizer or detach.",0,"Which object does the optimizer step alter? Not a request to fix reshaping or detach.",2),
        ("grad may be absent but my question is what flatten does to the batch dimension",0,"flatten is not the question; where did the absent grad disappear",1),
        ("leave the trouble with gradients and weights for tomorrow; why is the hidden state rank three",0,"leave hidden state and gradients for tomorrow; why are the weights tied to the old network",2),
        ("想知道为何两个实例拿到的权重不同，梯度链等一下",2,"想知道为何梯度回不到输入，两份实例等一下",1),
        ("别碰 optimizer 和梯度，我只是在问这个 batch 怎么拼",0,"别碰 batch 和梯度，我只是在问 optimizer 为什么还是旧的对象",2),
        ("跳过 BN 和旧优化器，我想看这次 detach 有没有断开反传",1,"跳过 detach 和旧优化器，我想看 BN 为什么训练和验证结果不同",0),
        ("我今天追的是优化器保存哪份参数，不是梯度或 RMSNorm",2,"我今天追的是 RMSNorm 为什么用平方均值，不是优化器或梯度",0),
        ("先别脱离上下文追着权重跑，我想弄清梯度在哪一层开始变成 None",1,"先别脱离上下文找梯度，我想弄清权重被写进哪一份 layer",2),
    ],
}

def flat(pairs):
    return [(q,y) for l,a,r,b in pairs for q,y in ((l,a),(r,b))]

def main():
    torch.set_num_threads(1)
    tr,de,_=corpus()
    train=unpack(tr)+flat(PAIRS["train"])
    valid=unpack(de)+flat(PAIRS["dev"])
    test=flat(PAIRS["test"])
    sets=[{q.casefold() for q,y in x} for x in (train,valid,test)]
    assert all(len(a&b)==0 for a,b in itertools.combinations(sets,2))
    vocab={s:i+2 for i,s in enumerate(sorted({c for q,y in train for c in units(q)}))}
    def packed(x):return encode([q for q,y in x],vocab),torch.tensor([y for q,y in x])
    x,y=packed(train);dv,dy=packed(valid);te,ty=packed(test)
    # Both facts proven: every contrast isolates language relevance from evidence.
    two=lambda n:torch.ones((n,2),dtype=torch.bool)
    devfacts,testfacts=two(len(valid)),two(len(test))
    # Generic + both facts => clarify, not pick one arbitrarily.
    dy_route=torch.where(dy==3,0,dy)
    a=torch.arange(len(train)-2*len(PAIRS["train"]),len(train),2);b=a+1
    out={"rows":[len(train),len(valid),len(test)],"matched_test_pairs":len(test)//2,
         "test_sha":hashlib.sha256(json.dumps(test,ensure_ascii=False).encode()).hexdigest(),"metrics":{}}
    for seed,order,paired in itertools.product((311,337,347),(False,True),(False,True)):
      torch.manual_seed(seed)
      net=Model(len(vocab)+2,order)
      opt=torch.optim.AdamW(net.parameters(),lr=.02,weight_decay=.09)
      for _ in range(65):
        opt.zero_grad(set_to_none=True)
        z=net(x);loss=F.cross_entropy(z,y,weight=y.bincount().float().pow(-.5))
        if paired:
          l,r=z[a],z[b]
          # Match real contradictory targets, not arbitrary in-batch negatives.
          u=torch.arange(len(a))
          keep=torch.stack([l[u,y[a]]-l[u,y[b]],r[u,y[b]]-r[u,y[a]]])
          loss=loss+.4*F.relu(2-keep).mean()
        loss.backward();opt.step()
      with torch.no_grad():
        vp,tp=net(dv).softmax(1),net(te).softmax(1)
      def grade(t):
        m=metric(policy(vp,devfacts,t),dy_route);return (-m["wrong"],m["right"],t)
      t=max([i/20 for i in range(20)]+[.98,1.01],key=grade)
      raw=policy(tp,testfacts,0)
      def review(p):
        m=metric(p,ty)
        m["both_pair_correct"]=int((p.eq(ty).reshape(-1,2).all(1)).sum())
        m["irrelevant_emitted"]=int(((ty==0)&(p!=0)).sum())
        return m
      out["metrics"][f'{"GRU" if order else "DAN"}/{seed}/paired={paired}']={"threshold":t,
        "dev":metric(policy(vp,devfacts,t),dy_route),"test":review(policy(tp,testfacts,t)),"raw":review(raw)}
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
