"""Current dashboard: visible conditions, no Data/firebreaks, and live response."""
import asyncio
import os
from pathlib import Path

from playwright.async_api import async_playwright,expect

URL = os.environ.get('FIREGUARD_URL','http://127.0.0.1:8765')
OUT = Path(__file__).resolve().parents[1]/'reports'


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={'width':1366,'height':768})
        errors = []
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(URL)
        svg = page.locator('svg[aria-label="Synthetic fire model map"]')
        await expect(svg).to_be_visible(timeout=60000)
        await expect(page).to_have_title('Smart Fireguard')
        await expect(page.get_by_role('heading',name='Smart Fireguard',exact=True)).to_be_visible()
        await expect(page.get_by_role('button',name='Data',exact=True)).to_have_count(0)
        await expect(svg.get_by_text('Firebreak',exact=True)).to_have_count(0)
        initial = await svg.inner_html()
        direction = page.get_by_role('combobox',name='Wind toward',exact=True)
        await direction.click()
        await page.get_by_role('option',name='West ←',exact=True).click()
        await expect(page.locator('p').filter(has_text='Wind 5.4 mph west').first).to_be_visible()
        speed = page.get_by_role('spinbutton',name='Wind (mph)',exact=True)
        await speed.fill('20')
        await speed.press('Enter')
        await expect(page.locator('p').filter(has_text='Wind 20.0 mph west').first).to_be_visible()
        assert await svg.inner_html() != initial
        for label,value in [('Fuel moisture (%)','30'),('Base spread (%)','55')]:
            field = page.get_by_role('spinbutton',name=label,exact=True)
            await field.fill(value)
            await field.press('Enter')
            await expect(field).to_have_value(value)
        for mode in ['Random','Optimize']:
            await page.get_by_role('radio',name=mode,exact=True).click()
            await expect(page.get_by_role('radio',name=mode,exact=True)).to_be_checked()
            await expect(page.get_by_role('button',name='Play',exact=True)).to_be_enabled()
            await page.get_by_role('button',name='Play',exact=True).click()
            await expect(speed).to_be_disabled()
            await page.wait_for_function("()=>[...document.querySelectorAll('p')].some(e=>/Playing · step [3-9]/.test(e.textContent))",timeout=30000)
            await page.get_by_role('button',name='Pause',exact=True).click()
            await expect(page.get_by_role('button',name='Play',exact=True)).to_be_visible()
            await expect(speed).to_be_enabled()
            await expect(page.get_by_text('0.000 mi traveled',exact=True)).to_have_count(0)
            await expect(page.locator('[data-vehicle]')).to_have_count(3)
            await expect(svg.get_by_text('Firebreak',exact=True)).to_have_count(0)
            await page.get_by_role('button',name='Reset',exact=True).click()
            await expect(page.get_by_text('0.000 mi traveled',exact=True)).to_be_visible()
        assert not errors,errors
        assert await page.evaluate('document.documentElement.scrollHeight <= innerHeight + 5')
        OUT.mkdir(exist_ok=True)
        await page.screenshot(path=str(OUT/'wind-controls-dashboard.png'),full_page=True)
        await browser.close()
    print('PASS: wind direction/speed, moisture/spread controls, both route modes, three trucks, reset, one-screen layout; no Data or firebreaks')


if __name__ == '__main__':
    asyncio.run(main())
