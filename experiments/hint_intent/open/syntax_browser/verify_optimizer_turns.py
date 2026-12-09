"""Same questions, different parameter identities; offline desktop evidence trial."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import re
from pathlib import Path
from statistics import median
from playwright.sync_api import sync_playwright, expect
import torch


def fixture(stale=True, alternate=False):
    T, N, M, O = ("th", "layers", "linear", "train") if alternate else ("torch", "nn", "m", "opt")
    header = ["import torch" + (f" as {T}" if alternate else ""),
              "from torch import nn" + (f" as {N}" if alternate else ""),
              f"{M} = {N}.Linear(1, 1, bias=False)"]
    opt = f"{O} = {T}.optim.SGD({M}.parameters(), lr=0.1)"
    weight = f"{M}.weight = {N}.Parameter({T}.tensor([[1.0]]))"
    front = [opt, weight] if stale else [weight, opt]
    end = [f"{M}({T}.ones(1, 1)).sum().backward()", f"{O}.step()"]
    lines = header + front + end
    if alternate:
        lines.insert(3, "# arrange objects first")
    return "\n".join(lines) + "\n"


def oracle():
    reports={}
    for stale in (True, False):
        for alternate in (True, False):
            source = fixture(stale, alternate)
            ns={}
            prefix, _ = source.rsplit(".step()", 1)
            before, _ = prefix.rsplit("\n", 1)
            with redirect_stdout(StringIO()):
                exec(compile(before, "<authored parameter identity control>", "exec"), ns)
            m, opt = [ns[k] for k in (("linear", "train") if alternate else ("m", "opt"))]
            old=m.weight.item()
            captured=opt.param_groups[0]["params"][0] is m.weight
            grad=m.weight.grad.item()
            opt.step()
            assert captured == (not stale)
            assert grad == 1. and abs(m.weight.item() - (1. if stale else .9)) < 1e-7
            reports[(("stale" if stale else "bound")+("-alt" if alternate else ""))]={
                "capturedCurrentObject":captured,"before":old,"after":m.weight.item(),"gradient":grad}
    return reports


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--bundle",type=Path,required=True)
    ap.add_argument("--holdout",type=Path,required=True)
    ap.add_argument("--chromium",required=True)
    args=ap.parse_args()
    corpus=args.holdout.read_bytes()
    rows=json.loads(corpus)
    programs={k:fixture(k.startswith("stale"),k.endswith("-alt")) for k in ("stale","bound","stale-alt","bound-alt")}
    programs["opaque"]=programs["stale"].replace("m(torch.ones(1, 1)).sum().backward()", "another_helper(m)")
    known=oracle()
    data=[]; estimates=[]
    bundle=args.bundle.resolve()
    deps=bundle.parent/"node_modules"/"@lezer"
    licenses="\n\n".join((deps/n/"LICENSE").read_text() for n in ("python","lr","common","highlight"))
    code=bundle.read_text()
    assert "</script" not in code.lower()
    standalone=bundle.with_name("optimizer-followup-offline.html")
    standalone.write_text("<!doctype html><meta charset=utf-8><!--\n"+licenses+"\n--><script>"+code+"</script>")
    r=Path.cwd()
    with sync_playwright() as pw:
        br=pw.chromium.launch(executable_path=args.chromium,args=["--no-sandbox","--enable-precise-memory-info"])
        local=br.new_page(offline=True)
        req=[];local.on("request",lambda x:req.append(x.url))
        local.goto(standalone.as_uri())
        kinds=local.evaluate("""([q1,q2,src])=>{
          const trial=NNlabOptimizerTurns.oneEvidenceTurn();
          return [trial.ask(q1,src,'mlp').kind,trial.ask(q2,src,'mlp').kind,trial.ask(q2,src,'mlp').kind]
        }""",[rows[0][2],rows[0][3],programs["stale"]])
        assert kinds==["stale","compare-object","clarify"] and req==[standalone.as_uri()]
        local.close()
        for name,src,q1,q2,w1,w2,*condition in rows:
            page=br.new_page(offline=True,viewport={"width":1280,"height":820})
            outbound=[];errs=[]
            page.on("request",lambda x:outbound.append(x.url) if x.url.startswith(("http:","https:")) else None)
            page.on("pageerror",lambda x:errs.append(str(x)))
            page.goto((r/"index.html").as_uri()+"#mlp/coding")
            ed=page.locator("#code-cell")
            original=programs[src]
            ed.fill(original)
            page.locator("#open-hints").press("Enter")
            page.add_script_tag(path=args.bundle.resolve())
            page.evaluate("""()=>{
              window._study=NNlabOptimizerTurns.oneEvidenceTurn();
              const attach=()=>document.getElementById('code-cell')?.addEventListener('input',window._study.clear);
              attach();window.addEventListener('hashchange',()=>{window._study.clear();queueMicrotask(attach)})
            }""")
            def ask(text):
                question=page.locator("#hint-question")
                question.fill(text);question.press("Enter")
                prod=page.locator("#hint-result")
                expect(prod).to_be_visible()
                got=prod.inner_text()
                result=page.evaluate("""q=>{
                    const src=document.getElementById('code-cell').value,t=performance.now();
                    const result=_study.ask(q,src,location.hash);
                    return {result, ms:performance.now()-t, heap:performance.memory.usedJSHeapSize}
                }""",text)
                estimates.append([result["ms"],result["heap"]])
                val=result["result"]
                if val.get("hint"):
                    assert "\n" not in val["hint"] and len(val["hint"])<145
                return got,val["kind"],val.get("hint")
            h1,k1,v1=ask(q1)
            expect(ed).to_have_value(original)
            if condition==["edit"]:ed.fill(original+"\n# draft changed")
            if condition==["revert"]:ed.fill(original+"\n# temporary");ed.fill(original)
            if condition==["switch"]:
                page.evaluate("window.location.hash='cnn/coding'")
                expect(page.locator("#open-hints")).to_be_visible()
                ed.fill(original)
                page.locator("#open-hints").press("Enter")
            saved=ed.input_value()
            h2,k2,v2=ask(q2)
            expect(ed).to_have_value(saved)
            assert not outbound and not errs,(outbound,errs)
            line=re.search(r"当前草稿第\s*(\d+)\s*行",h1)
            # Minimal comparator: remember the line returned by the shipped tool.
            # Then a narrow follow-up repeats that line, without interpreting it.
            ref=bool(line and not condition and re.fullmatch(
                r"(?:What should I check first\?|Which value should I compare\?|如果只看一个值，下一步先看哪个？)",q2))
            line_baseline={"firstLine":int(line[1]) if line else None,
                           "nextLine":int(line[1]) if ref else None,
                           "nextRelevant":bool(ref and w2!="clarify")}
            data.append({"family":name,"draft":src,"candidate":[k1,k2],"expected":[w1,w2],
                         "shipped":[h1,h2],"lineOnlyBaseline":line_baseline})
            page.close()
        br.close()
    def judgment(position):
        right=wrong=missed=defer=0
        for v in data:
            got,w=(v[key][position] for key in ("candidate","expected"))
            if got==w:
                if got=="clarify":defer+=1
                else:right+=1
            elif got=="clarify":missed+=1
            else:wrong+=1
        return dict(grounded=right,wrong=wrong,missed=missed,correctlyDeferred=defer)
    assert data[0]["shipped"]==data[1]["shipped"]
    assert data[0]["candidate"]==["stale","compare-object"] and data[1]["candidate"]==["bound","compare-value"]
    print(json.dumps(dict(oracle=known,first=judgment(0),next=judgment(1),holdout_sha=sha256(corpus).hexdigest(),
                          first_eval_median_ms=median(x[0] for x in estimates[::2]),
                          sampled_page_js_heap_bytes=max(x[1] for x in estimates),
                          bundle_bytes=bundle.stat().st_size,standalone_html_bytes=standalone.stat().st_size,
                          line_repeats=sum(v["lineOnlyBaseline"]["nextLine"] is not None for v in data),
                          relevant_line_repeats=sum(v["lineOnlyBaseline"]["nextRelevant"] for v in data),details=data),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
