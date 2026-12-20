"""Check source-grounded autograd feedback, not arbitrary Python execution."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import which
from playwright.sync_api import sync_playwright, expect

CASES = [
    ('mlp', 'a = head(inputs)\nview_for_chart = a.detach()\nmetric = view_for_chart\nobjective = criterion(metric, y)',
     '我只想让图表不留梯度，为什么 `objective` 的反传受影响？', 4, 2, '传进损失的是原变量还是分离后的变量'),
    ('cnn', 'peak = reduce(batch)\nval = peak.item()\nmetric = to_output(val)',
     'Why has backpropagation stopped around `metric`?', 3, 2, 'Python 数'),
    ('rnn', 'synth = rnn(inp)\nreplica = synth.clone()',
     'Where should I look first for a missing gradient on `replica`?', 2, 2, 'clone() 本身不会切断'),
    ('resnet', 'cached = source.detach()\nreplica = cached.clone()\nscore = transform(replica)',
     'At line 3 how should I check the gradient?', 3, 1, 'detach() 的结果'),
]
NEGATIVE = [
    ('cached = source.detach()\nz = transform(cached)', 'What is the output width of `z`?'),
    ('cached = source.detach()\nz = transform(cached)', 'Not about gradients; compare the size of `z`.'),
    ('cached = source.detach()\nif training:\n    cached = original\nz = transform(cached)', 'Why no gradient via `z`?'),
    ('cached = source.detach()\ncached = original()\nz = transform(cached)', 'Why no gradient via `z`?'),
    ('cached = source.detach()\ncached += delta\nz = transform(cached)', 'Why no gradient via `z`?'),
    ('cached = source.detach()\nvalue = real_input\nz = transform(value)', 'Why no gradient via `z`?'),
    ('# cached = source.detach()\ncached = real_input\nz = transform(cached)', 'Why no gradient via `z`?'),
    ('text = """\ncached = source.detach()\n"""\ncached = real_input\nz = transform(cached)', 'Why no gradient via `z`?'),
]

def main():
    parser=ArgumentParser()
    parser.add_argument('--chromium',default=which('chromium'))
    parser.add_argument('--baseline',type=Path)
    args=parser.parse_args()
    if not args.chromium:
        parser.error('supply --chromium')
    current=Path(__file__).resolve().parents[3]/'index.html'
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=args.chromium,args=['--no-sandbox'])

        def evaluate(url, baseline=False):
            page=browser.new_page(offline=True,viewport={'width':1280,'height':840})
            external, faults=[],[]
            page.on('request',lambda r:external.append(r.url) if r.url.startswith(('http:','https:','ws:','wss:')) else None)
            page.on('pageerror',lambda e:faults.append(str(e)))

            def ask(lesson,draft,question):
                page.goto(url+'#'+lesson+'/coding')
                editor=page.locator('#code-cell')
                editor.fill(draft)
                page.locator('#open-hints').click()
                q=page.locator('#hint-question')
                q.fill(question)
                q.press('Enter')
                expect(editor).to_have_value(draft)
                return page.locator('#hint-result')

            scores=[]
            for lesson,draft,q,line,checkpoint,want in CASES:
                result=ask(lesson,draft,q)
                text=result.inner_text()
                pass_=want in text and f'第 {checkpoint} 行' in text
                scores.append(pass_)
                if baseline:
                    continue
                assert pass_,text
                jump=page.locator('#hint-question-line')
                expect(jump).to_have_text(f'查看第 {line} 行')
                if line!=checkpoint:
                    cp=page.locator('#hint-grad-checkpoint')
                    expect(cp).to_have_text(f'查看第 {checkpoint} 行')
                    cp.click()
                    editor=page.locator('#code-cell')
                    assert editor.evaluate('(e)=>e.value.slice(e.selectionStart,e.selectionEnd)')==draft.splitlines()[checkpoint-1]
                    editor.fill(draft+'\n')
                    expect(cp).to_have_count(0)
                    expect(result).to_have_text('')
            for draft,q in NEGATIVE:
                result=ask('mlp',draft,q)
                assert '草稿里的梯度检查点' not in result.inner_text(),(draft,q,result.inner_text())
            assert not external and not faults,(external,faults)
            page.close()
            return sum(scores)

        before=evaluate(args.baseline.resolve().as_uri(),True) if args.baseline else None
        after=evaluate(current.as_uri())
        if before is not None:
            print(f'Development mechanism fixture: baseline {before}/{len(CASES)}, candidate {after}/{len(CASES)}.')
        print(f'{after} targeted line-specific clues, {len(NEGATIVE)} negative controls, no draft writes or remote requests.')
        browser.close()

if __name__=='__main__':
    main()
