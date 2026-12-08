"""Offline workbench probe; no student code is executed or sent anywhere."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from hashlib import sha256
import argparse
import json
import shutil
import time

def capture(root, fixtures, chromium):
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chromium, args=['--no-sandbox'])
        try:
            for row in fixtures:
                page = browser.new_page(offline=True,viewport={'width':1280,'height':840})
                page.set_default_timeout(5000)
                errors, remote = [], []
                page.on('pageerror', lambda err: errors.append(str(err)))
                page.on('request', lambda r: remote.append(r.url) if r.url.startswith(('http:','https:','ws:','wss:')) else None)
                t0=time.perf_counter()
                page.goto((root/'index.html').as_uri()+'#'+row.get('lesson','mlp')+'/coding')
                editor=page.locator('#code-cell')
                editor.fill(row['code'])
                page.locator('#open-hints').click()
                inp=page.locator('#hint-question')
                ready=time.perf_counter()
                if inp.is_visible():
                    inp.fill(row['question'])
                    inp.press('Enter')
                    result=page.locator('#hint-result')
                    expect(result).to_be_visible()
                    out=result.inner_text()
                    state='answered'
                else:
                    expect(page.locator('#ide-guide')).to_be_visible()
                    out=''
                    state='no_free_text_entry'
                done=time.perf_counter()
                expect(editor).to_have_value(row['code'])
                assert not errors and not remote,(row['family'],errors,remote)
                page.close()
                yield {'family':row['family'],'lesson':row.get('lesson','mlp'),'question':row['question'],
                       'draft_sha256':sha256(row['code'].encode()).hexdigest(),'reply':out,'state':state,'load_ms':round((ready-t0)*1000,1),'reply_ms':round((done-ready)*1000,1)}
        finally:
            browser.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--fixture',type=Path,required=True)
    parser.add_argument('--chromium',default=shutil.which('chromium'))
    args=parser.parse_args()
    if not args.chromium:
        parser.error('supply --chromium')
    fixtures=[json.loads(s) for s in args.fixture.read_text().splitlines() if s.strip()]
    assert len(fixtures)==len({r['family'] for r in fixtures}), 'Keep problem families unique in this split.'
    for result in capture(args.repo.resolve(),fixtures,args.chromium):
        print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
