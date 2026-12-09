"""Private pilot: can order disambiguate two competing antecedents?"""
from collections import Counter
import hashlib,json,re,sys
from pathlib import Path
import numpy as np, torch
from torch import nn
sys.path.insert(0,str(Path.cwd()/'experiments/hint_intent'))
from train import fit, vec, forward, softmax
torch.set_num_threads(1)

# "a" and "b" stand for two different locally grounded candidate topics. The
# network cannot choose any unproved diagnosis or see a student's code.
train_specs=[
 "check {want} first ; skip {other}", "leave {other} aside and look at {want}",
 "ignore {other} then check {want}", "look into {want}, not {other}",
 "do not discuss {other}; try {want}", "i am asking about {want}; hold off on {other}",
 "start with {want} and forget {other}", "only revisit {want}, leave {other}",
 "先检查 {want} ，先别看 {other}", "忽略 {other} ，继续看 {want}",
 "不用管 {other} ，我想问 {want}", "给我 {want} 的线索，不要发 {other} 那条",
 "跳过 {other} 。先处理 {want}", "先来 {want} ，不聊 {other}",
 "not {other} ; let's look at {want}", "先看 {want} ， {other} 暂停",
 "skip {other} first then discuss {want}", "解释 {want} ，先不要解释 {other}"
]
train_pause=[
 "skip both {a} and {b}", "hold off on {b} and {a}",
 "don't give hints for either {a} or {b}", "stop ; not {a} and not {b}",
 "先别告诉我 {a} 和 {b}", "我都还不想看 {b} 或 {a}",
 "hold both {a} and {b}", "不要提示 {a} 也不要讲 {b}"
]
val_specs=[
 "ignore {other} for now ; check {want} for me",
 "look at {want} first and leave {other} aside",
 "归根结底我想看 {want} ， {other} 先别看",
 "先别谈 {other} ，只检查一下 {want}",
 "could we look at {want} after we skip {other}?"
]
val_pause=["i will try both {a} and {b} myself ; no hints", "现在 {a} 和 {b} 都先别提示"]
test_specs=[
 "can you check {want} without discussing {other}",
 "i can handle {other} ; could you look into {want} instead",
 "i meant look at {want} ; hold off talking about {other}",
 "we can skip {other} this time ; what do i look at for {want}",
 "先别把 {other} 当成问题；请帮我检查 {want}",
 "我已经知道 {other} ，现在只看 {want} 行吗",
 "{other} 我想先自己试； {want} 能给我一点提示吗",
 "要不先拿 {want} 做检查？ {other} 这次不用管",
 "话题从 {other} 换到 {want} 行不行",
 "leave the question about {other} ; start with the one about {want}",
 "关于 {want} ，看哪一步？ {other} 那题不是我问的",
 "we need {want} not {other} for this run",
 "ignore my old question about {other}; turn to {want}",
 "no need to explain {other} for now ; show which part of {want} to check"
]
test_pause=[
 "could we stop before talking about either {a} or {b}?",
 "do not look at {a}, and leave {b} untouched too",
 "这次两边都不要提示， {a} 或 {b} 都一样",
 "就把 {b} 先搁着吧， {a} 也不着急",
 "let me test this first ; no hint for {a} or {b}",
 "不想继续这个。先不看 {a} ，也不看 {b} 。",
 "we can leave {a} and {b} for another day",
 "i'm not asking you to check {a} or {b}"
]
def samples(patterns, stops):
    selected=[(f.format(want=a,other=b),i) for f in patterns for i,(a,b) in enumerate([('@a','@b'),('@b','@a')])]
    paused=[(f.format(a=a,b=b),2) for f in stops for a,b in [('@a','@b'),('@b','@a')]]
    return selected+paused
train=samples(train_specs,train_pause)
val=samples(val_specs,val_pause)
test=samples(test_specs,test_pause)
assert len({x for x,_ in train+val+test})==len(train+val+test)
def tokens(s):return re.findall(r'@[ab]|[a-z]+|[\u4e00-\u9fffa-z0-9]|[^\w\s]',s.lower())
for i in range(0,len(test_specs)*2,2):
    assert Counter(tokens(test[i][0]))==Counter(tokens(test[i+1][0]))
keys={v:i+2 for i,v in enumerate(sorted({w for t,_ in train for w in tokens(t)}))}
enc=lambda t:[keys.get(w,1) for w in tokens(t)]
def xyz(rows):
    seq=[torch.tensor(enc(t)) for t,_ in rows]
    return nn.utils.rnn.pad_sequence(seq,batch_first=True),torch.tensor([len(a) for a in seq]),torch.tensor([y for t,y in rows])
def train_seq(seed,held=None):
    torch.manual_seed(seed)
    e=nn.Embedding(len(keys)+2,16,padding_idx=0)
    gru=nn.GRU(16,20,batch_first=True,bidirectional=True)
    fc=nn.Linear(40,3)
    opt=torch.optim.AdamW([*e.parameters(),*gru.parameters(),*fc.parameters()],lr=.02,weight_decay=.015)
    def logits(rows):
        x,n,y=xyz(rows)
        _,h=gru(nn.utils.rnn.pack_padded_sequence(e(x),n,batch_first=True,enforce_sorted=False))
        return fc(torch.cat((h[0],h[1]),-1)),y
    for _ in range(140):
        opt.zero_grad(set_to_none=True);lx,y=logits(train);nn.functional.cross_entropy(lx,y).backward();opt.step()
    with torch.no_grad():
        return [logits(r)[0].softmax(-1).numpy() for r in (val,held if held is not None else test)],sum(v.numel() for module in (e,gru,fc) for v in module.parameters())
def bag(t):
    v=np.zeros(len(keys)+2,dtype=np.float32)
    for token in enc(t):v[token]+=1
    return v/max(1,np.linalg.norm(v))
def train_mlp(f,held=None):
    x=lambda rs:np.stack([f(t) for t,_ in rs])
    w=fit(x(train),np.array([y for _,y in train]),3,24)
    return [softmax(forward(x(r),w)[0]) for r in (val,held if held is not None else test)],sum(v.size for v in w)
def grading(rows,p,threshold=0.,margin=0.):
    ids=p.argsort(1)[:,::-1]
    picked=[int(i) if q[i]>=threshold and q[i]-q[j]>=margin else -1 for q,(i,j,_) in zip(p,ids)]
    gold=[y for _,y in rows]
    answer=sum(a==y!=2 for a,y in zip(picked,gold))
    wrong=sum(a in (0,1) and a!=y for a,y in zip(picked,gold))
    hold=sum(a not in (0,1) and y==2 for a,y in zip(picked,gold))
    paired=sum(picked[i:i+2]==gold[i:i+2] for i in range(0,len(picked),2) if gold[i]!=2)
    return dict(grounded=answer,wrong=wrong,held=hold,pairs_both_correct=paired),picked
def calibrate(v):
    ok=[]
    for t in [.45,.55,.65,.75,.85,.95]:
      for m in [.05,.1,.2,.3]:
        scores,_=grading(val,v,t,m)
        if scores['wrong']==0:ok.append((scores['grounded'],t,m))
    return max(ok)[1:] if ok else (1.01,1.01)
if __name__=="__main__":
    out={}
    for name,trainer in [('unigram_MLP',lambda:train_mlp(bag)),('char_2_3gram_MLP',lambda:train_mlp(vec)),
                         ('BiGRU_seed_101',lambda:train_seq(101)),('BiGRU_seed_102',lambda:train_seq(102))]:
        (v,h),n=trainer()
        gate=calibrate(v)
        ungated,_=grading(test,h)
        gated,picks=grading(test,h,*gate)
        out[name]={'parameters':n,'float32_bytes_excluding_vocab':4*n,'validation_gate':list(gate),'raw':ungated,'selective':gated,'picks':picks}
    print(json.dumps({'train':len(train),'validation':len(val),'frozen_test':len(test),'action_pairs':len(test_specs),
     'pause_controls':2*len(test_pause),'test_sha256':hashlib.sha256(json.dumps(test,ensure_ascii=False).encode()).hexdigest(),'models':out},indent=2))
