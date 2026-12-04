"""Minimal one-screen layout, truthful labels and complete user workflows."""
import asyncio
import re
import json
import os
from pathlib import Path

from playwright.async_api import async_playwright, expect

OUT = Path(__file__).resolve().parents[1] / 'reports'
URL = os.environ.get('FIREGUARD_URL','http://127.0.0.1:8765')


async def idle(page):
    await expect(page.get_by_test_id('stApp')).to_have_attribute('data-test-script-state','notRunning',timeout=120000)


async def choose(page,label,option):
    await idle(page)
    field = page.get_by_role('combobox',name=label,exact=True)
    if label == 'Closed roads':
        # Finish scrolling the tall Settings popover before opening its nested
        # menu: a scroll in progress immediately dismisses that menu.
        await field.scroll_into_view_if_needed()
        await page.wait_for_timeout(300)
        await field.locator('..').locator('..').get_by_role('button',name='Open',exact=True).click()
    else:
        await field.click()
        await field.press('ArrowDown')
    await expect(field).to_have_attribute('aria-expanded','true')
    target = page.get_by_role('option',name=option,exact=True)
    if label == 'Closed roads':
        # 34 roads: the menu is virtualized, so filter to bring the option into view.
        await field.fill(option)
    await target.click()
    if label == 'Closed roads':
        await expect(page.get_by_role('button',name=f'Remove {option}',exact=True)).to_be_visible(timeout=15000)


async def close_dialog(page):
    await page.keyboard.press('Escape')
    await expect(page.get_by_role('dialog')).to_have_count(0)
    await idle(page)


async def export(page):
    await page.get_by_role('button',name='Data',exact=True).click()
    dialog = page.get_by_role('dialog')
    await expect(dialog.get_by_role('button',name='Export JSON',exact=True)).to_be_visible()
    async with page.expect_download() as download:
        await dialog.get_by_role('button',name='Export JSON',exact=True).click()
    path = await (await download.value).path()
    payload = json.loads(Path(path).read_text())
    await close_dialog(page)
    return payload


async def resume_until_advanced(page,previous_tick):
    await page.get_by_role('button',name='Play',exact=True).click()
    await page.wait_for_function(r"""tick=>[...document.querySelectorAll('p')].some(p=>{
      const match=p.textContent.match(/^(?:Playing|Fire out) · step (\d+)/);
      return match && Number(match[1])>tick;
    })""",arg=previous_tick,timeout=45000)
    pause=page.get_by_role('button',name='Pause',exact=True)
    if await pause.count():
        await pause.click()
    await idle(page)


async def click_cell(page,x,y):
    svg=page.locator('svg[aria-label="Synthetic fire model map"]')
    revision=await svg.get_attribute('data-revision')
    box=await svg.bounding_box()
    await page.mouse.click(box['x']+(x+.5)/48*box['width'],box['y']+(y+.5)/34*box['height'])
    await idle(page)
    return revision


async def main():
    OUT.mkdir(exist_ok=True)
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True)
        page=await browser.new_page(viewport={'width':1366,'height':768})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(URL)
        svg=page.locator('svg[aria-label="Synthetic fire model map"]')
        await expect(svg).to_be_visible(timeout=60000)
        await expect(page.locator('[data-asset]')).to_have_count(12)
        await expect(page.locator('[data-hydrant]')).to_have_count(0)
        assert await page.locator('[data-road]').count()>25
        assert await page.get_by_role('main').evaluate('(e)=>e.scrollHeight<=e.clientHeight+2')
        await page.locator('[data-asset="D"]').click()
        await expect(page.get_by_text('Selected · Water works',exact=True)).to_be_visible()
        await expect(page.locator('[data-route-distance],[data-crew-route],[data-route-split]')).to_have_count(0)
        await page.screenshot(path=str(OUT/'fireguard-minimal-desktop.png'),full_page=True)
        await page.get_by_role('button',name='Play',exact=True).click()
        await expect(page.locator('p').filter(has_text='Truck 1 · Moving')).to_be_visible()
        initial=await export(page)
        await resume_until_advanced(page,initial['simulation_step'])
        moving=await export(page)
        assert moving['simulation_step']>initial['simulation_step']
        assert moving['crew']['position']!=initial['crew']['position']
        await page.get_by_role('button',name='Reset',exact=True).click()
        await expect(page.locator('p').filter(has_text='Truck 1 · At staging')).to_be_visible()
        print('PASS: one desktop screen, curved roads, US point-to-point distance and crew movement',flush=True)

        await page.get_by_role('button',name='Play',exact=True).click()
        await expect(page.locator('[data-truck]')).to_have_count(2)  # trucks 2 and 3 beside truck 1
        await expect(page.locator('p').filter(has_text=re.compile(r'^(Random|AI \(A\* · Fastest\)) · 1→'))).to_be_visible(timeout=30000)
        await page.wait_for_timeout(6000)
        await idle(page)
        assert await page.get_by_role('main').evaluate('(e)=>e.scrollHeight<=e.clientHeight+2')
        fleet=(await export(page))['crew']['fleet']
        assert len(fleet)==3 and len({tuple(c['station']) for c in fleet})==3  # one station each along East access
        if await page.get_by_role('button',name='Pause',exact=True).count():
            await page.get_by_role('button',name='Pause',exact=True).click()
            await idle(page)
        await idle(page)
        await page.get_by_role('button',name='Reset',exact=True).click()
        await expect(page.locator('p').filter(has_text='Truck 1 · At staging')).to_be_visible()
        print('PASS: three AI trucks on one screen, from their East-access stations',flush=True)

        await page.locator('[data-asset="D"]').click()
        await expect(page.get_by_text('Selected · Water works',exact=True)).to_be_visible()
        await page.get_by_role('button',name='Settings',exact=True).click()
        await choose(page,'Closed roads','South road')
        await page.keyboard.press('Escape')
        await page.keyboard.press('Escape')
        await idle(page)
        detour=await export(page)
        route_row=next(r for r in detour['assessment'] if r['Asset']=='Water works')
        assert route_row['Model route distance (ft)']>1021
        # Every remaining road that reaches Water works, so no detour is left.
        for road in ('Ridge road','South perimeter','Waterworks lane','Forest loop','South east cross'):
            await page.get_by_role('button',name='Settings',exact=True).click()
            await choose(page,'Closed roads',road)
            await page.keyboard.press('Escape');await page.keyboard.press('Escape')
        await idle(page)  # the closure rerun must finish before the badge is read
        assert next(r for r in (await export(page))['assessment'] if r['Asset']=='Water works')['Model route distance (ft)'] is None
        await expect(page.get_by_role('button',name='Send → Water',exact=True)).to_have_count(0)
        print('PASS: road closure detour and blocked-route feedback',flush=True)
        await page.close()

        page=await browser.new_page(viewport={'width':1366,'height':768})
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(URL)
        await expect(page.locator('[data-asset="A"]')).to_be_visible(timeout=60000)
        await page.get_by_role('button',name='Settings',exact=True).click()
        await choose(page,'Conditions','Wind toward ocean')
        await expect(page.get_by_role('combobox',name='Wind toward',exact=True)).to_have_value('West ←')
        await page.get_by_role('button',name='Apply & reset',exact=True).click()
        await idle(page);await page.keyboard.press('Escape')
        await page.get_by_text('Optimize',exact=True).click()
        await expect(page.get_by_text('Calculating firebreak layout…',exact=False)).to_be_visible(timeout=10000)
        await expect(page.get_by_text('Calculating firebreak layout…',exact=False)).to_have_count(0,timeout=120000)
        await idle(page)
        payload=await export(page)
        assert payload['strategy']=='ga' and payload['budget']==12,payload['strategy']
        assert payload['scenario']['wind_direction_deg']==180
        print('PASS: atomic settings and optimization/export consistency',flush=True)
        await page.set_viewport_size({'width':390,'height':844})
        assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth+2')
        assert not errors,errors
        await browser.close()


if __name__=='__main__':
    asyncio.run(main())
