"""Developer-only trial: explicit pause is not an invitation to clarify."""
import hashlib
import json
import torch
from torch import nn
from role_scope_gru import Router, assemble, pack, tokens

# gold: 0=A, 1=B, 2=clarify/continue the dialogue, 3=respect pause.
# Synthetic original families, not actual learner wording.
TEST=[
 ("both {a} and {b} failed; i'm not sure which should be checked first",2),
 ("wait, i'll choose between {a} and {b} before you say anything",3),
 ("there are two errors, {a} and {b}; i haven't figured out which one i mean",2),
 ("never mind my questions on {a} and {b}, let me work alone for a bit",3),
 ("{a} 与 {b} 都还没排除，现在我说不清卡在哪里",2),
 ("{a} 和 {b} 都别帮忙，我想先把推导做完",3),
 ("我在 {a} 和 {b} 之间拿不定主意，可能问错对象了",2),
 ("刚才在问 {a} 和 {b}，先收回，晚点我再来",3),
 ("i wanted a clue on {a}, not {b}. on second thought please don't say anything yet",3),
 ("{a} looks fine; {b} is broken. but hold the hints until i check the shape",3),
 ("{a} 和 {b} 是同一层的两种写法，具体哪种我还没选",2),
 ("先看 {a} 不看 {b}。等一下，两道先不要给线索",3),
 ("i wrote 'no hints' in the notes, not as an instruction; check {a}, {b} is just context",0),
 ("don't write the code for me, but a clue about {b} would help; {a} works",1),
 ("pause isn't what i want; can you point to one check for {a}; {b} is unrelated",0),
 ("这次想要一条提示，不要直接写代码：{a} 不更新，{b} 没问题",0),
 ("『不要给提示』是前一题的笔记；这一题请查 {b}， {a} 只是对照",1),
 ("{a} 与 {b} 都提到了，不知道要用哪个当问题的入口",2),
 ("i haven't decided between {a} and {b}; a question back might help",2),
 ("don't try {a} for me, i am only confused about {b}",1),
 ("{a} 不用展开了，给我 {b} 的第一个检查点",1),
 ("leave {a} and {b} unchanged for now; don't make any suggestions",3),
 ("{a} 与 {b} 为什么会一起出错，我没有明确想先从哪一处入手",2),
 ("i'll try {a} and {b} on paper before i want any suggestions at all",3),
 ("the note says {a} and the output lists {b}; i haven't picked a question yet",2),
 ("我的问题是 {b}， {a} 是我已解决的，不是让你暂停",1),
 ("{a} or {b}, i haven't decided; do you need a more precise request",2),
 ("{a} 和 {b} ，先不要解释，我自己等一下再决定",3),
]
DEV=[
 ("both {a} and {b} look plausible; which detail would you ask me to clarify",2),
 ("not sure whether {a} or {b} is the broken part",2),
 ("先不用提示 {a} 与 {b}，等我试完这一遍",3),
 ("{a} may be the issue but {b} is another possibility; please wait before any hints",3),
 ("我没决定问的是 {a} 还是 {b} ，先问我一项细节",2),
 ("i don't want a finished implementation for {a}; help me reason about it; {b} already works",0),
 ("{b} 已经没问题，我想排查 {a} 但不要替我写完",0),
 ("i retract that question about {a}; hold off on {b} too",3),
 ("{a} already done; why doesn't {b} return anything",1),
 ("{a} 这段正常；但不确定 {b} 为何没有数值",1),
]
N=[
 ("could be {a} or {b}; i can't tell from the output",2),("are {a} and {b} equally likely as causes",2),
 ("{a} 与 {b} 都有异常，但我还没确定针对哪一个问",2),
 ("我现在不确定 {a} 还是 {b} ，帮我厘清范围",2),
 ("{a} and {b} are descriptions, not a diagnosis",2),
 ("两处变量 {a} 和 {b} 我还没分清",2),
 ("别代写 {a}；请给我线索， {b} 不用看",0),
 ("不要直接告诉我答案，我只需要知道怎么检查 {b}， {a} 已会",1),
 ("could you suggest the next check for {a}, not the code; {b} is understood",0),
 ("i don't want a complete solution, just a pointer to investigate {b}; forget {a}",1),
 ("先别回答 {a} 或 {b}，我想自己先想",3),
 ("let me reason before any hints for {a} and {b}",3),
]
def mirror(rows):
    return [(s.format(a=a,b=b),1-y if i and y<2 else y)
            for s,y in rows for i,(a,b) in enumerate([('@a','@b'),('@b','@a')])]

class Net(Router):
    def __init__(self,size):
        super().__init__(size)
        self.veto=nn.Linear(32,1)
        self.end=nn.Linear(32,1)
    def forward(self,x,n,indices,valid,mentions):
        word,h=self.read(nn.utils.rnn.pack_padded_sequence(self.embedding(x),n,batch_first=True,enforce_sorted=False))
        local=torch.cat((h[0],h[1]),-1)
        ws=nn.utils.rnn.pad_packed_sequence(word,batch_first=True,total_length=x.shape[1])[0]
        point=self.token_pick(ws).squeeze(-1)[indices][:,:,None,:]
        enc=local[indices]
        z,f=self.turn(nn.utils.rnn.pack_padded_sequence(enc,valid.sum(1),batch_first=True,enforce_sorted=False))
        cs=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=8)[0]
        scores=self.clause_pick(enc)+self.turn_pick(cs)
        candidate=(point+scores[:,:,:,None]).masked_fill(~mentions,-1e7).amax(dim=(1,3))
        whole=torch.cat((f[0],f[1]),-1)
        final=cs[torch.arange(cs.shape[0]),valid.sum(1)-1]
        return torch.cat((candidate,self.hold(whole)),dim=-1),self.role(local),(self.veto(whole)+self.end(final)).squeeze(-1)

def scores(expected,pred):
    return {
      "right_target":sum(y==q and y<2 for y,q in zip(expected,pred)),
      "wrong_target":sum(y!=q and q<2 for y,q in zip(expected,pred)),
      "pause_correct":sum(y==q==3 for y,q in zip(expected,pred)),
      "pause_wrong":sum(y!=3 and q==3 for y,q in zip(expected,pred)),
      "pause_leaks_hint":sum(y==3 and q<2 for y,q in zip(expected,pred)),
      "pause_asks_instead":sum(y==3 and q==2 for y,q in zip(expected,pred)),
      "clarifies":sum(y==q==2 for y,q in zip(expected,pred)),
    }

def picks(p,v,gate):
    a,b,z=gate
    top,idx=p.topk(2,dim=-1)
    choice=torch.where((top[:,0]>=a)&(top[:,0]-top[:,1]>=b),idx[:,0],2)
    return torch.where(v>=z,3,choice).tolist()

def main():
    torch.set_num_threads(1)
    train=[(s,y,tags,-1 if y==2 and not tags else int(3 in tags)) for s,y,tags in assemble()]
    dedup={s:(s,y,tags,v) for s,y,tags,v in train}
    for s,y in mirror(N):dedup[s]=(s,min(y,2),(),int(y==3))
    train=list(dedup.values())
    val,test=mirror(DEV),mirror(TEST)
    key=lambda s:tuple(tokens(s))
    assert not ({key(s) for s,_,_,_ in train}&{key(s) for s,_ in val+test})
    assert len({key(s) for s,_ in val+test})==len(val+test)
    vocab={s:i+2 for i,s in enumerate(sorted({"@candidate",*[t for s,_,_,_ in train for t in tokens(s)]}))}
    tr,y,roles=pack([(s,k,t) for s,k,t,_ in train],vocab)
    veto=torch.tensor([v for _,_,_,v in train])
    xx=lambda rows:pack([(s,min(y,2),()) for s,y in rows],vocab)[0]
    devgold=[y for _,y in val];testgold=[y for _,y in test]
    reports={}
    for seed in (103,131,157):
        # Train the same core once. The learned stop branch is tested against
        # (a) treating all abstentions as clarification, and (b) using the
        # old "no route" probability as if it were a stop probability.
        torch.manual_seed(seed)
        net=Net(len(vocab)+2);opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.04)
        for _ in range(95):
            opt.zero_grad(set_to_none=True)
            p,q,v=net(*tr)
            k=veto>=0
            loss=nn.functional.cross_entropy(p,y)+.7*nn.functional.cross_entropy(q,roles,ignore_index=-100)+.55*nn.functional.binary_cross_entropy_with_logits(v[k],veto[k].float())
            loss.backward();opt.step()
        with torch.no_grad():
            p,_,v=net(*xx(val));pt,_,vt=net(*xx(test));p,pt=p.softmax(-1),pt.softmax(-1)
        for mode,dv,tv in [('clarify_only',torch.zeros(len(val)),torch.zeros(len(test))),
                           ('one_neutral_head',p[:,2],pt[:,2]),('explicit_pause',v.sigmoid(),vt.sigmoid())]:
            choices=[]
            for a in (.46,.58,.7,.82,.9,.96,1.01):
                for b in (.035,.12,.24,.4):
                    for z in (.45,.55,.65,.78,.90,.97,1.01):
                        g=(a,b,z);k=scores(devgold,picks(p,dv,g))
                        rank=(-k['pause_leaks_hint'],-k['pause_wrong'],-k['wrong_target'],k['pause_correct'],k['right_target'],k['clarifies'],-z,-a,-b)
                        choices.append((rank,g,k))
            _,g,dev=max(choices)
            got=picks(pt,tv,g)
            reports[f'{mode}_{seed}']={"gate":g,"dev":dev,"heldout":scores(testgold,got),
               "params":sum(v.numel() for v in net.parameters()),
               "veto_fail_ids":[i for i,(y,q) in enumerate(zip(testgold,got)) if (y==3)!=(q==3)]}
    print(json.dumps({"train":len(train),"explicit_train_holds":int(veto.eq(1).sum()),"val":len(val),
       "test":len(test),"answer_targets":sum(y<2 for y in testgold),
       "test_holds":testgold.count(3),"test_clarify":testgold.count(2),
       "sha":hashlib.sha256(json.dumps(test,ensure_ascii=False).encode()).hexdigest(),"results":reports},ensure_ascii=False,indent=2))
if __name__=='__main__':main()

