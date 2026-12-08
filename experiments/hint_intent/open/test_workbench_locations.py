"""Exercise location grounding and RNN free text with no kernel or network."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
import argparse
import shutil


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--chromium', default=shutil.which('chromium'))
    chromium = args.parse_args().chromium
    if not chromium:
        args.error('supply --chromium')
    html = Path(__file__).resolve().parents[3] / 'index.html'
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chromium, args=['--no-sandbox'])
        page = browser.new_page(offline=True, viewport={'width':1280,'height':840})
        traffic, faults = [], []
        page.on('request', lambda r: traffic.append(r.url) if r.url.startswith(('http:', 'https:', 'ws:', 'wss:')) else None)
        page.on('pageerror', lambda e: faults.append(str(e)))
        draft = 'x = seq\n# compare after step zero\ny = layer(x)\n'
        for lesson in ('rnn', 'mlp', 'cnn', 'resnet', 'densenet'):
            page.goto(html.as_uri() + f'#{lesson}/coding')
            editor = page.locator('#code-cell')
            editor.fill(draft)
            page.locator('#open-hints').click()
            q = page.locator('#hint-question')
            expect(q).to_be_focused()
            result = page.locator('#hint-result')

            def ask(text, reply):
                q.fill(text)
                q.press('Enter')
                expect(result).to_contain_text(reply)
                expect(editor).to_have_value(draft)

            ask('At line 3, what should I measure first?', '当前草稿第 3 行')
            jump = page.locator('#hint-question-line')
            jump.click()
            assert editor.evaluate('(e) => e.value.slice(e.selectionStart,e.selectionEnd)') == 'y = layer(x)'
            ask('第2行这里怎么理解？', '空行或以 # 开头')
            ask('我找不到第 9 行？', '当前草稿只有 4 行')
            expect(jump).to_have_count(0)
            q.fill('Compare line 1 and line 3?')
            q.press('Enter')
            expect(jump).to_have_count(0)
            ask('我想看看第3行，先不要再提示了', '好，先不提示')
            expect(jump).to_have_count(0)
            ask('第3行应该怎么看？', '当前草稿第 3 行')
            editor.fill('x = other')
            expect(jump).to_have_count(0)
            expect(result).to_have_text('')
            if lesson == 'rnn':
                editor.fill(draft)
                ask('What happens when I change the temporal step?', '哪一步的实际结果和你预期不同')
                ask('RuntimeError: Expected hidden size (2, 4, 8), got [4, 2, 8]', '初始状态')
                topic = page.locator('#hint-topic')
                topic.select_option('sequence')
                ask('line 32?', '逐步输出还是最终状态')
                page.locator('#hint-more').click()
                expect(result).to_contain_text('batch_first')
                page.locator('#show-guide').click()
                expect(page.locator('#ide-guide')).to_contain_text('写两层，再逐位读出')
                page.locator('#show-examples').click()
                expect(page.locator('#ide-examples')).to_contain_text('按框看示例')
        assert not traffic and not faults, (traffic, faults)
        browser.close()
    print('Five desktop workbenches: source-line links, clarification, opt-out, stale-draft invalidation; RNN free text, diagnostic, second-level hint and existing guide; zero network requests.')


if __name__ == '__main__':
    main()
