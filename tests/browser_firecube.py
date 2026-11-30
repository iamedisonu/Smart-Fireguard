"""Check the measured FireCube model results in the single dashboard's Data dialog."""
import asyncio
import json
from pathlib import Path

from playwright.async_api import async_playwright, expect

from browser_response import idle

ROOT = Path(__file__).resolve().parents[1]


async def main():
    report = json.loads((ROOT/'reports/firecube/summary.json').read_text())
    assert report['source_doi']=='10.5281/zenodo.6475592'
    assert report['metrics']['test']['rows']>0
    assert report['guidance_ready'] is False and report['applied_to_street_simulation'] is False
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True)
        page=await browser.new_page(viewport={'width':1366,'height':768})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto('http://127.0.0.1:8765')
        await expect(page.locator('[data-asset="A"]')).to_be_visible(timeout=60000)
        await page.get_by_role('button',name='Data',exact=True).click()
        dialog=page.get_by_role('dialog')
        await dialog.get_by_role('tab',name='FireCube ML',exact=True).click()
        await expect(dialog.get_by_role('heading',name='FireCube · historical risk baseline',exact=True)).to_be_visible()
        await expect(dialog.get_by_text('Below reference baseline',exact=False)).to_be_visible()
        await expect(dialog.get_by_text('Limited geographic and seasonal sample.',exact=False)).to_be_visible()
        await expect(dialog.get_by_text('Held-out next-day scores',exact=False)).to_be_visible()
        await expect(dialog.locator('[data-testid*="VegaLite"]')).to_be_visible(timeout=15000)
        async with page.expect_download() as download:
            await dialog.get_by_role('button',name='Download model report',exact=True).click()
        path=await (await download.value).path()
        exported=json.loads(Path(path).read_text())
        assert exported['subset_sha256']==report['subset_sha256']
        assert exported['metrics']==report['metrics']
        await idle(page)
        await page.screenshot(path=str(ROOT/'reports/fireguard-firecube-results.png'),full_page=True)
        assert not errors,errors
        await browser.close()
        print('PASS: official FireCube provenance, held-out measured metrics, risk-score chart and report download')


if __name__=='__main__':
    asyncio.run(main())
