"""Prominent values, honest speed units and actual automatically chosen splits."""
import asyncio
import re

from playwright.async_api import async_playwright, expect

from browser_response import URL, OUT, idle, export, resume_until_advanced, choose


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={'width':1366,'height':768})
        errors = []
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(URL)
        await expect(page.locator('[data-asset]')).to_have_count(12,timeout=60000)
        await expect(page.get_by_text('Top priority',exact=True)).to_have_count(0)
        await expect(page.get_by_text('All 12 assets',exact=True)).to_have_count(0)
        await expect(page.get_by_role('button',name='Step',exact=True)).to_have_count(0)
        await expect(page.get_by_text(re.compile(r'Wind [0-9.]+ mph east · Fire'))).to_be_visible()
        await idle(page)
        assert await page.locator('main').evaluate('(e)=>e.scrollHeight<=e.clientHeight+2')
        initial = await export(page)
        assert initial['fire_front_advance_ft_per_update'] is None
        await page.get_by_role('button',name='Play',exact=True).click()
        # Trucks start at separate stations, so shared-route splits are optional; any shown must be real.
        await expect(page.locator('p').filter(has_text=re.compile(r' · 1→'))).to_be_visible(timeout=15000)
        planned = await export(page)
        roads = {tuple(point) for road in planned['roads'] for point in road['points']}
        assert all(tuple(split['point']) in roads and len(split['groups'])>1 for split in planned['dispatch_splits'])
        east_jobs = [c['destination'] for c in planned['crew']['fleet']]
        await resume_until_advanced(page,planned['simulation_step'])
        advanced = await export(page)
        assert advanced['fire_front_advance_ft_per_update']>=0
        assert advanced['fire_growth_acres_per_update']>=0
        assert advanced['wind_mph']==initial['wind_mph']
        await expect(page.get_by_text(re.compile(r'Wind .* · Fire (?:out|[\d,]+ ft/step)'))).to_be_visible()
        assert await page.locator('main').evaluate('(e)=>e.scrollHeight<=e.clientHeight+2')
        await page.screenshot(path=str(OUT/'fireguard-values-wind-splits.png'),full_page=True)
        await expect(page.get_by_role('button',name='Settings',exact=True)).to_have_count(0)
        assert not errors,errors
        await browser.close()
        print('PASS: priority list, mph wind, modeled front advance, splits on real roads when shown,  one-page layout and no Step control')


if __name__=='__main__':
    asyncio.run(main())
