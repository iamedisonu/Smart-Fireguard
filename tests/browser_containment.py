"""Replay full incidents through the visible Play/Pause/Reset controls."""
import asyncio
import json
import os
import re
from pathlib import Path

from playwright.async_api import async_playwright,expect

URL = os.environ.get('FIREGUARD_URL','http://127.0.0.1:8765')
OUT = Path(__file__).resolve().parents[1]/'reports'


async def main():
    rows = []
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={'width':1366,'height':768})
        errors = []
        page.on('pageerror',lambda error:errors.append(str(error)))
        await page.goto(URL)
        await expect(page.get_by_role('button',name='Play',exact=True)).to_be_visible(timeout=60000)
        for mode in ['Random','Optimize']:
            await page.get_by_role('radio',name=mode,exact=True).click()
            await expect(page.get_by_role('radio',name=mode,exact=True)).to_be_checked()
            await page.get_by_role('button',name='Play',exact=True).click()
            await expect(page.locator('p').filter(has_text=re.compile(r'^Playing · step'))).to_be_visible()
            status = page.locator('p').filter(has_text=re.compile(r'^Fire out · step'))
            await expect(status).to_be_visible(timeout=180000)
            await expect(page.locator('[data-vehicle]')).to_have_count(3)
            await expect(page.get_by_role('button',name='Play',exact=True)).to_be_disabled()
            await expect(page.locator('[data-active-spray]')).to_have_count(0)
            for truck in range(1,4):
                await expect(page.get_by_text(f'Truck {truck} · Standing by',exact=True)).to_be_visible()
            rows.append({'mode':mode,'status':await status.text_content(),'dispatch':await page.locator('p').filter(has_text='Fleet extinguished:').text_content()})
            await page.screenshot(path=str(OUT/f'containment-{mode.lower()}-complete.png'),full_page=True)
            await page.get_by_role('button',name='Reset',exact=True).click()
            await expect(page.get_by_text('0.000 mi traveled',exact=True)).to_be_visible()
            print('PASS',rows[-1],flush=True)
        assert not errors,errors
        await browser.close()
    (OUT/'containment-browser.json').write_text(json.dumps(rows,indent=2))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    asyncio.run(main())
