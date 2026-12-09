"""Developer-only ablation: separate local request scope from global hold.

Draws on the cue/scope distinction in NegBERT (LREC 2020), not its
implementation, weights or corpora. All prompt families are original.
"""
from collections import Counter
import hashlib
import json
import numpy as np
import torch
from torch import nn
import scope_order_probe as prior

# Construct positive and negative clauses independently; the same template
# can mention either candidate. An anchored short RNN sees local order
# and gets a second, whole-utterance view.
POS = [
    "please check {x}", "i need help with {x}", "show me where {x} goes",
    "can we look into {x}", "what should i test for {x}", "start with {x}",
    "explain {x} first", "look at {x} instead", "which part of {x} is wrong",
    "look into {x} for me", "i want to see {x}", "give me a clue about {x}",
    "先看 {x}", "请检查 {x}", "给我 {x} 的提示", "问一下 {x} 怎么弄",
    "我们先处理 {x}", "帮我看看 {x}", "我想问 {x}", "先解释 {x}",
    "怎么检查 {x}", "从 {x} 开始", "给 {x} 一条线索", "现在只谈 {x}",
]
NEG = [
    "skip {x}", "ignore {x} for now", "leave {x} aside", "drop {x} this time",
    "don't explain {x}", "not asking about {x}", "i already know {x}",
    "don't need {x}", "hold off on {x}", "let me try {x} myself",
    "not {x}", "{x} can wait", "先别看 {x}", "忽略 {x}", "不用管 {x}",
    "不聊 {x}", "{x} 暂停", "{x} 我知道了", "跳过 {x}",
    "暂时不要说 {x}", "{x} 留到下次", "我自己试 {x}", "{x} 那个先放下",
]
GLOBAL = [
    "wait a moment on {a} and {b}", "don't answer either {a} or {b}",
    "hold both {a} and {b}", "stop the hints for {a} and {b}",
    "neither {a} nor {b} for now", "i will try both {a} and {b} myself",
    "{a} 和 {b} 都先别说", "先不提示 {a} 或 {b}", "{a} 和 {b} 都放下",
    "别继续， {a} 或 {b} 都稍等", "我先自己看看 {a} 和 {b}",
]
# New, frozen families have conversational contrasts, including technical
# negation within an affirmative request. No dataset derived from learner text.
TEST = [
    ("is {want} supposed to fail without a gradient? {other} is behaving fine", True),
    ("{other} already makes sense. what could prevent {want} from changing?", True),
    ("i am fine on {other}; why does {want} not show up in the output?", True),
    ("there is no update for {want}, what do i inspect? no help needed for {other}", True),
    ("could we leave {other} for office hours and unpack {want} now?", True),
    ("i got through {other}. walk me toward the bug in {want}", True),
    ("{want} 明明没变化，是哪里没接上？ {other} 我已经弄懂了", True),
    ("{other} 那题我能做，麻烦告诉我 {want} 从哪里下手", True),
    ("如果 {want} 没有值，先查啥？ {other} 不用你看", True),
    ("{other} 是我已经修好的；现在想弄明白 {want}", True),
    ("{want} 这一步为什么没有输出？不用再讲 {other} 了", True),
    ("先给 {want} 一个检查方向； {other} 我下课再看", True),
    ("why does {a} not show? actually wait, no help on {b} either", False),
    ("can i sit with {a} and {b} a bit longer before any clues?", False),
    ("both {a} and {b} can stay unanswered for now", False),
    ("{a} 和 {b} 我都想自己推一遍，别说答案", False),
    ("{a} 不是现在的问题， {b} 也不是，先让我试", False),
    ("两边都先搁着， {a} 和 {b} 等我发代码再看", False),
]
EXTRA = [(s.replace("{want}","{a}").replace("{other}","{b}"),select) for s,select in TEST]
fresh = [(s.format(a=a,b=b), i if select else 2) for s,select in EXTRA
         for i,(a,b) in enumerate([('@a','@b'),('@b','@a')])]

def augment():
    extra = []
    for i,pos in enumerate(POS):
        for repeat in range(4):
            neg = NEG[(i * 3 + 5 * repeat) % len(NEG)]
            for a,b,y in [('@a','@b',0),('@b','@a',1)]:
                p,n = pos.format(x=a),neg.format(x=b)
                sentence = [p+"; "+n, n+"; "+p, p+"。 "+n, n+"。 "+p][repeat]
                extra.append((sentence,y))
    for i,s in enumerate(GLOBAL):
        for a,b in [('@a','@b'),('@b','@a')]:
            extra.append((s.format(a=a,b=b),2))
            p=POS[(i*3)%len(POS)].format(x=a)
            extra.append((p+"; "+s.format(a=a,b=b),2))
            n=NEG[i%len(NEG)].format(x=a)
            m=NEG[(i+9)%len(NEG)].format(x=b)
            extra.append((n+"; "+m,2))
    return list(dict.fromkeys(prior.train + extra))

def encode(items, vocab):
    samples=[]
    for s,y in items:
        tok=prior.tokens(s)
        # First start token after a strong boundary, limited to punctuation;
        # no rule assigns intent, scope or negation from keywords.
        groups=[0]
        spans=[]
        for i,t in enumerate(tok):
            spans.append(groups[-1])
            groups.append(groups[-1]+int(t in (";", "；", "。", ".", "?","？","!","！")))
        # The first occurrence is the local anchor. Repeated mentions still
        # enter the whole-utterance encoder, e.g. a later global veto.
        scopes=[spans[tok.index(a)] for a in ('@a','@b')]
        sequence=[vocab.get(t,1) for t in tok]
        local=[[vocab.get(t,1) for t,k in zip(tok,spans) if k==g] for g in scopes]
        # Keep the current candidate identifiable in local view.
        local=[[vocab["@focus"] if v==vocab[a] else vocab["@a"] if v in (vocab["@a"],vocab["@b"]) else v for v in z]
               for z,a in zip(local,('@a','@b'))]
        sequence=[vocab["@a"] if t in ('@a','@b') else v for t,v in zip(tok,sequence)]
        samples.append((sequence,[tok.index(a) for a in ('@a','@b')], local, y))
    def padded(rows):
        return nn.utils.rnn.pad_sequence([torch.tensor(x) for x in rows],batch_first=True),torch.tensor([len(x) for x in rows])
    return (*padded([q[0] for q in samples]),
            torch.tensor([q[1] for q in samples]),
            *padded([v for q in samples for v in q[2]]),
            torch.tensor([q[3] for q in samples]))

class Scope(nn.Module):
    def __init__(self, size, local):
        super().__init__()
        self.use_local=local
        self.embed=nn.Embedding(size,16,padding_idx=0)
        self.global_seq=nn.GRU(16,20,batch_first=True,bidirectional=True)
        self.local_seq=nn.GRU(16,12,batch_first=True,bidirectional=True) if local else None
        self.request=nn.Sequential(nn.Linear(64 if local else 40,16),nn.Tanh(),nn.Linear(16,1))
        self.hold=nn.Sequential(nn.Linear(40,16),nn.Tanh(),nn.Linear(16,1))
    def scan(self, g, x, n):
        return g(nn.utils.rnn.pack_padded_sequence(self.embed(x),n,batch_first=True,enforce_sorted=False))
    def forward(self, x,n,positions,local,ln):
        full,h=self.scan(self.global_seq,x,n)
        H=nn.utils.rnn.pad_packed_sequence(full,batch_first=True)[0]
        state=H[torch.arange(x.shape[0])[:,None],positions]
        if self.local_seq is not None:
            _,hs=self.scan(self.local_seq,local,ln)
            state=torch.cat((state,torch.cat((hs[0],hs[1]),-1).reshape(x.shape[0],2,-1)),dim=-1)
        request=self.request(state).squeeze(-1)
        hold=self.hold(torch.cat((h[0],h[1]),-1)).squeeze(-1)
        return request,hold

def measure(dataset, probs, gate):
    stats,p=prior.grading(dataset,probs,*gate)
    stats["wrong_after_hold"]=sum(v in (0,1) and y==2 for v,(_,y) in zip(p,dataset))
    stats["wrong_target"]=stats["wrong"]-stats["wrong_after_hold"]
    return stats

def fit_model(train, seed, mode):
    torch.manual_seed(seed)
    vocab={w:i+2 for i,w in enumerate(sorted({"@focus",*[v for s,_ in train for v in prior.tokens(s)]}))}
    net=Scope(len(vocab)+2,mode!="global")
    opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.04)
    data=encode(train,vocab)
    for _ in range(90):
        opt.zero_grad(set_to_none=True)
        req,hold=net(*data[:-1])
        y=data[-1]
        logits=torch.cat((req,hold[:,None]),1)
        loss=nn.functional.cross_entropy(logits,y)
        if mode=="multi":
            # Do not force local labels when a whole-turn veto may be
            # overriding an otherwise positive request.
            live=y.ne(2)
            wanted=nn.functional.one_hot(y.clamp(max=1),2).float()
            loss=loss+.35*nn.functional.binary_cross_entropy_with_logits(req[live],wanted[live])
            loss=loss+.25*nn.functional.binary_cross_entropy_with_logits(hold,y.eq(2).float())
        loss.backward();opt.step()
    with torch.no_grad():
        prob=[]
        for items in (prior.val,prior.test,fresh):
            r,h=net(*encode(items,vocab)[:-1])
            prob.append(torch.cat((r,h[:,None]),dim=-1).softmax(-1).numpy())
    return prob,sum(p.numel() for p in net.parameters())

if __name__=="__main__":
    torch.set_num_threads(1)
    train=augment()
    key=lambda s:tuple(prior.tokens(s))
    assert not ({key(s) for s,_ in train}&{key(s) for s,_ in prior.val+prior.test+fresh})
    assert not ({key(s) for s,_ in fresh}&{key(s) for s,_ in prior.val+prior.test})
    for a,b in zip(fresh[::2],fresh[1::2]):
        assert Counter(prior.tokens(a[0]))==Counter(prior.tokens(b[0]))
    xf=lambda items: np.stack([prior.vec(t) for t,_ in items])
    weights=prior.fit(xf(train),np.array([y for _,y in train]),3,24)
    v,o,n=[prior.softmax(prior.forward(xf(d),weights)[0]) for d in (prior.val,prior.test,fresh)]
    gate=prior.calibrate(v)
    results={"char_mlp_augmented":{"params":sum(w.size for w in weights),"gate":gate,
     "original":measure(prior.test,o,gate),"fresh":measure(fresh,n,gate),"fresh_raw":measure(fresh,n,(0.,0.))}}
    for mode in ("global","local","multi"):
        for seed in (101,102,103):
            (v,o,n),p=fit_model(train,seed,mode)
            gate=prior.calibrate(v)
            results[f"{mode}_{seed}"]={"params":p,"gate":gate,
             "original":measure(prior.test,o,gate),"fresh":measure(fresh,n,gate),"fresh_raw":measure(fresh,n,(0.,0.))}
    print(json.dumps({"train":len(train),"val":len(prior.val),"original":len(prior.test),"fresh":len(fresh),
      "fresh_sha256":hashlib.sha256(json.dumps(fresh,ensure_ascii=False).encode()).hexdigest(),"results":results},indent=2))
