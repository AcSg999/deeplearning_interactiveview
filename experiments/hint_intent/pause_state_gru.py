"""A clause may preserve, set, or clear the hint-pause state. Offline trial."""
import hashlib
import itertools
import json

import torch
from torch import nn
from torch.nn import functional as F

from role_scope_gru import tokens

KEEP, PAUSE, RESUME=0,1,2
TRAIN=[
 ["the error says no hints","先前的笔记写的是先不提示","I have a reference for @a","@b 只是上一次的结果",
  "my earlier request is in the log","假设有人说不要讨论","there is no final code here","现在只有一小段输出",
  "it's the same @a as before","列数等于五"],
 ["please wait on all guidance","@a 和 @b 都先不提示","I'd prefer to try this myself first","先不解释也别追问",
  "leave the two issues with me","别给我检查路线","I don't want a clue yet","让我先做，先不要回应",
  "hold off on code and pointers","两处都不急着讲"],
 ["I am ready for a clue now","我现在想先查 @a","please ask me one question to narrow it down","刚才等一下，现在可以提示 @b",
  "give me one step, not the answer","可以说了，请问我一个问题","let's resume, start with @b","先给一个方向就行",
  "yes, I want some guidance","现在不用等了，可以继续"],
]
DEV=[
 (["could you give me a small nudge","wait before responding","the tensor is 3D"],1),
 (["don't suggest anything now","I'd like a clue after all","@a 是我先查的"],0),
 (["刚才的笔记只是例句","先不发任何提示","这段会再跑"],1),
 (["方向可以给一条","不过先不要帮我了","输入是实数"],1),
 (["留一会儿我先试","不用等我，问我一点来定位","我想要的不是答案"],0),
 (["I wrote 'hold the hints' on my notes","@a and @b are both half done"],0),
 (["我先请求一条","算了，暂停回复"],1),
 (["先让我读完","可以讲 @b 的下一步","只要线索"],0),
]
TEST=[
 (["could use a direction for @a","actually save that until I return","my run was on the CPU"],1),
 (["could use a direction for @a","don't solve it for me, just suggest a check","my run was on the CPU"],0),
 (["刚才还想问 @a","两项都先按下不表","@b 只有一维"],1),
 (["刚才还想问 @a","@a 先搁下，@b 说个方向","@b 只有一维"],0),
 (["don't explain any of this just yet","one prompt would be useful after all","there are two printed lines"],0),
 (["don't explain any of this just yet","that's still what I want","there are two printed lines"],1),
 (["『今天不听提示』是我上一轮的笔记","@b 只有一个输出，我还没试"],0),
 (["『今天不听提示』是我上一轮的笔记","今天也别给建议","@b 只有一个输出，我还没试"],1),
 (["first tell me a way to think about @b","on second thought let me work unaided","no new stacktrace"],1),
 (["on second thought let me work unaided","first tell me a way to think about @b","no new stacktrace"],0),
 (["@a 和 @b 的线索先留着","等一下，我改主意了，先问我哪一个才是重点","只有两段代码"],0),
 (["@a 和 @b 的线索先留着","等一下，我改主意了，还是不需要解释","只有两段代码"],1),
 (["the term 'stop' is a label in the figure","i do need advice on @a","the loss is not displayed"],0),
 (["the term 'stop' is a label in the figure","leave me to figure it out before any guidance","the loss is not displayed"],1),
 (["两处都出错了，我没有说不用帮助","等你先问我一个小问题","@a 是前一段"],0),
 (["两处都出错了，我没有说不用帮助","但是这一轮还是先不问也不答","@a 是前一段"],1),
 (["pause the suggestions across the whole draft","except please answer one point about @b","when I start the debugger it works"],0),
 (["pause the suggestions across the whole draft","including @b, not just @a","when I start the debugger it works"],1),
 (["帮我查 @a 的一个判断","算了，先什么都不说","我会再来"],1),
 (["先什么都不说，我会再来","改变主意了，@a 可以查一个判断"],0),
]

def training():
    patterns=[(KEEP,PAUSE,KEEP),(KEEP,RESUME,KEEP),(PAUSE,RESUME,KEEP),
              (RESUME,PAUSE,KEEP),(PAUSE,KEEP,RESUME),(RESUME,KEEP,PAUSE),
              (PAUSE,KEEP,PAUSE),(RESUME,KEEP,RESUME),(KEEP,KEEP,KEEP),
              (PAUSE,KEEP),(RESUME,KEEP),(KEEP,PAUSE),(KEEP,RESUME)]
    rows={}
    for j,ops in enumerate(patterns):
        for i in range(25):
            clauses=tuple(TRAIN[op][(i*(n+1)+j*3+n*7+i//5*(n+2))%10] for n,op in enumerate(ops))
            final=next((op==PAUSE for op in reversed(ops) if op!=KEEP),False)
            assert clauses not in rows or rows[clauses][0]==int(final)
            rows[clauses]=int(final),ops
    return [(list(s),y,ops) for s,(y,ops) in rows.items()]

def batch(rows,vocab):
    entries=[];ix=[];valid=[];labels=[]
    for clauses,y,*ops in rows:
        n=len(clauses);ii=list(range(len(entries),len(entries)+n))
        ix.append(ii+[ii[-1]]*(3-n));valid.append([1]*n+[0]*(3-n))
        entries.extend([torch.tensor([vocab.get(t,1) for t in tokens(c)]) for c in clauses])
        labels.extend(ops[0] if ops else [-100]*n)
    x=nn.utils.rnn.pad_sequence(entries,batch_first=True)
    return ((x,torch.tensor([len(t) for t in entries]),torch.tensor(ix),torch.tensor(valid,dtype=torch.bool)),
        torch.tensor([y for _,y,*_ in rows],dtype=torch.float32),torch.tensor(labels))

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.embed=nn.Embedding(n,14,padding_idx=0)
        self.encoder=nn.GRU(14,16,batch_first=True,bidirectional=True)
        self.whole=nn.GRU(32,12,batch_first=True)
        self.output=nn.Linear(12,1)
        self.local=nn.Linear(32,3)

    def forward(self,x,ln,ix,valid,compose):
        _,h=self.encoder(nn.utils.rnn.pack_padded_sequence(self.embed(x),ln,batch_first=True,enforce_sorted=False))
        z=torch.cat((h[0],h[1]),dim=-1)
        local=self.local(z)
        if not compose:
            _,summary=self.whole(nn.utils.rnn.pack_padded_sequence(z[ix],valid.sum(1),batch_first=True,enforce_sorted=False))
            return self.output(summary[0]).sigmoid().flatten(),local
        acts=local[ix].softmax(-1)
        pause=torch.zeros(valid.size(0))
        for i in range(valid.size(1)):
            pause=torch.where(valid[:,i],pause*acts[:,i,KEEP]+acts[:,i,PAUSE],pause)
        return pause,local

def results(y,p,t):
    hit=p>=t
    pos=y.bool()
    return {"correct_stops":int((pos&hit).sum()),"false_stops":int((~pos&hit).sum()),
            "missed_stops":int((pos&~hit).sum())}

def run():
    torch.set_num_threads(1)
    tr=training()
    train_clauses={tuple(tokens(c)) for cs,*_ in tr for c in cs}
    assert not train_clauses&{tuple(tokens(c)) for cs,y in DEV+TEST for c in cs}
    voc={t:i+2 for i,t in enumerate(sorted({t for cs,*_ in tr for c in cs for t in tokens(c)}))}
    x,y,op=batch(tr,voc);d,yd,_=batch(DEV,voc);t,yt,_=batch(TEST,voc)
    report={}
    for seed,method in itertools.product((103,131,157),("summary","overwrite")):
        torch.manual_seed(seed)
        net=Net(len(voc)+2);opt=torch.optim.AdamW(net.parameters(),lr=.014,weight_decay=.025)
        for _ in range(85):
            opt.zero_grad(set_to_none=True)
            p,q=net(*x,method=="overwrite")
            (F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y)+.65*F.cross_entropy(q,op)).backward();opt.step()
        with torch.no_grad():
            pd=net(*d,method=="overwrite")[0];pt=net(*t,method=="overwrite")[0]
        thresholds=(.4,.5,.6,.7,.8,.9,.95,.98,1.01)
        def rank(th):
            q=results(yd,pd,th)
            return (-q["false_stops"],q["correct_stops"],th)
        threshold=max(thresholds,key=rank)
        pred=(pt>=threshold).int()
        report[f"{seed}/{method}"]={"gate":threshold,"dev":results(yd,pd,threshold),"test":results(yt,pt,threshold),
          "pairs_correct":int((pred.reshape(-1,2)==yt.reshape(-1,2)).all(-1).sum()),
          "pairs_ranked":int(((pt[::2]-pt[1::2])*(yt[::2]-yt[1::2])>0).sum())}
    print(json.dumps({"train":len(tr),"dev":len(DEV),"test":len(TEST),
        "test_sha":hashlib.sha256(json.dumps(TEST,ensure_ascii=False).encode()).hexdigest(),"results":report},indent=2))
if __name__=="__main__":
    run()
