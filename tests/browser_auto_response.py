"""One Play click starts the fleet; Pause and Reset stay coordinated."""
import asyncio
import re

from playwright.async_api import async_playwright, expect

from browser_response import URL, idle, export, resume_until_advanced


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={'width':1366,'height':768})
        errors = []
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(URL)
        await expect(page.get_by_role('button',name='Play',exact=True)).to_be_visible(timeout=60000)
        await idle(page)
        await expect(page.get_by_text('Look ahead',exact=True)).to_have_count(0)
        await expect(page.get_by_role('button',name='Fight fire',exact=True)).to_have_count(0)
        initial=await export(page)
        assert all(c['position']==c['station'] for c in initial['crew']['fleet'])  # each truck at its East-access station
        assert initial['crew']['fleet'][0]['station']==initial['crew']['start']
        await expect(page.locator('[data-crew-cluster="3"]')).to_have_count(0)
        await page.get_by_role('button',name='Play',exact=True).click()
        await expect(page.get_by_role('switch',name='AI dispatch',exact=True)).to_have_count(0)
        await expect(page.locator('p').filter(has_text=re.compile(r'^(Random|AI \(A\* · Fastest\)) · 1→'))).to_be_visible()
        await expect(page.locator('[data-crew]')).to_have_attribute('data-animating','true',timeout=45000)
        await page.get_by_role('button',name='Pause',exact=True).click()
        paused = await export(page)
        assert paused['crew']['ai_dispatch'] is True
        assert all(c['destination'] for c in paused['crew']['fleet'])
        await page.wait_for_timeout(1500)
        unchanged = await export(page)
        assert paused['crew']==unchanged['crew']
        assert paused['simulation_step']==unchanged['simulation_step']
        await expect(page.get_by_role('button',name='Step',exact=True)).to_have_count(0)
        await resume_until_advanced(page,paused['simulation_step'])
        stepped = await export(page)
        assert stepped['crew']['ai_dispatch'] is True
        await page.get_by_role('button',name='Reset',exact=True).click()
        await expect(page.locator('p').filter(has_text='Truck 1 · At staging')).to_be_visible()
        reset = await export(page)
        assert reset['simulation_step']==0
        assert all(c['position']==c['station'] for c in reset['crew']['fleet'])
        assert all(not c['destination'] and c['water']==64 for c in reset['crew']['fleet'])
        await page.get_by_role('button',name='Play',exact=True).click()
        await expect(page.locator('p').filter(has_text=re.compile(r'^(Random|AI \(A\* · Fastest\)) · 1→'))).to_be_visible()
        assert all(c['destination'] for c in (await export(page))['crew']['fleet'])
        assert not errors,errors
        await browser.close()
        print('PASS: Play alone dispatches the fleet; automatic missions persist through pause, resume, reset and restart')


if __name__=='__main__':
    asyncio.run(main())
