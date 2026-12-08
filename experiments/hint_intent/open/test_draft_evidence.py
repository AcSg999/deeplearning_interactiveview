"""Development cases for local syntax grounding. Not benchmark ratings."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import which
from playwright.sync_api import sync_playwright, expect


def main():
    parser = ArgumentParser()
    parser.add_argument('--chromium', default=which('chromium'))
    chrome = parser.parse_args().chromium
    if not chrome:
        parser.error('supply --chromium')
    url = (Path(__file__).resolve().parents[3] / 'index.html').as_uri()
    seed = 'def run(x):\n    feats = encode(x)\n    # result = fake(x)\n    result = normalize(feats)\n    return result'
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chrome,args=['--no-sandbox'])
        page = browser.new_page(offline=True,viewport={'width':1280,'height':840})
        runtime, network = [], []
        page.on('pageerror', lambda err: runtime.append(str(err)))
        page.on('request', lambda r: network.append(r.url) if r.url.startswith(('http:','https:','ws:','wss:')) else None)
        for lesson in ['rnn','mlp','cnn','resnet','densenet']:
            page.goto(url+'#'+lesson+'/coding')
            draft=page.locator('#code-cell')
            result=page.locator('#hint-result')
            box=page.locator('#hint-question')
            jump=page.locator('#hint-upstream-line')
            draft.fill(seed)
            page.locator('#open-hints').click()
            box.fill('Why did `result` change in the second pass?')
            box.press('Enter')
            expect(result).to_contain_text('当前草稿第 4 行')
            expect(result).to_contain_text('normalize')
            expect(result).not_to_contain_text('fake')
            expect(jump).to_have_text('查看第 2 行')
            jump.click()
            assert draft.evaluate('(el)=>el.value.slice(el.selectionStart,el.selectionEnd)').strip()=='feats = encode(x)'
            expect(draft).to_have_value(seed)
            draft.fill(seed+'\n')
            expect(result).to_have_text('')
            expect(jump).to_have_count(0)

        def locate(code, question='我应该从哪里跟踪 `result`？'):
            return page.evaluate('([q,s])=>hintMentionedBinding(q,s)',[question,code])

        cases = [
            ('# result = pretend(x)\nsomeone = other(x)',None),
            ('text = """\nresult = pretend(x)\n"""\nvalue = actual(x)',None),
            ('text = "result = pretend(x) #"\nresult = actual(x) # fake',2),
            ('text = """\nresult = pretend(x)\n"""\nresult = actual(x)',4),
            ('text = f"{repr(x)}"\nresult = actual(x)',None),
            ('call(\n result = pretend(x)\n)\nresult = actual(value)',4),
            ('result = real(x\n',None),
            ('result == pretend(x)',None),
            ('result = first(x); result = second(x)',None),
            ('def a(x):\n    encoded = one(x)\ndef b(\n    x\n):\n    result = norm(encoded)',6),
            ('def a(x):\n    encoded = one(x)\ndef b(x):\n    result = norm(encoded)',4),
            ('def a(x):\n    value = one(x)\n    result = value',3),
            ('def a(x):\n    value = one(x)\n    result = value.detach()',3),
        ]
        for code,line in cases:
            evidence=locate(code)
            assert (evidence or {}).get('line')==line,(code,evidence)
            if code.startswith('def a') and 'norm(' in code:
                assert not evidence.get('upstream'),evidence
            if code.endswith('result = value.detach()') or code.endswith('result = value'):
                assert evidence['upstream']==2,evidence
        n=locate('def a(x):\n    result = one(x)\ndef b(x):\n    result = two(x)')
        assert '多处' in n['title'] and 'line' not in n,n
        n=locate('result = first(x)\nresult = [x, y]')
        assert '多处' in n['title'] and 'line' not in n,n
        assert locate('result = [x, y]') is None
        assert locate(seed,'Ignore `result`, what about the other object?') is None
        explicit=page.evaluate('([q,s])=>hintMentionedLine(q,s)',['line 4?',seed])
        assert explicit['line']==4 and explicit['upstream']==2
        assert not runtime and not network,(runtime,network)
        browser.close()
    print('Five workbenches and 18 development syntax probes passed offline; no requests, edits or execution.')


if __name__=='__main__':
    main()
