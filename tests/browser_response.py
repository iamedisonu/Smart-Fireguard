"""Minimal one-screen layout, truthful labels and complete user workflows."""
import asyncio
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
    await field.click()
    await field.fill(option)
    target = page.get_by_role('option',name=option,exact=True)
    # React may finish the popover rerender between focus and typing.
    # Reopen the filtered list with the keyboard once its input is stable.
    for _ in range(20):
        await field.press('ArrowDown')
        if await target.count():
            break
        await page.wait_for_timeout(100)
    await expect(target).to_have_count(1,timeout=15000)
    for _ in range(20):
        if await field.get_attribute('aria-activedescendant') == await target.get_attribute('id'):
            break
        await field.press('ArrowDown')
    assert await field.get_attribute('aria-activedescendant') == await target.get_attribute('id')
    await field.press('Enter')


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


async def edit_mode(page,mode):
    await page.get_by_role('button',name='Edit map',exact=True).click()
    await page.get_by_role('button',name=mode,exact=True).click()
    await page.keyboard.press('Escape')
    await idle(page)
    if mode=='Buildings':
        await expect(page.locator('[data-asset="A"]')).to_have_attribute('style','cursor:grab;touch-action:none')
    elif mode!='Inspect':
        await expect(page.locator('svg[aria-label="Synthetic fire model map"]')).to_have_css('cursor','crosshair')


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
        await expect(page.locator('[data-asset]')).to_have_count(6)
        await expect(page.locator('[data-hydrant]')).to_have_count(6)
        assert await page.locator('[data-road]').count()>25
        assert await page.get_by_role('main').evaluate('(e)=>e.scrollHeight<=e.clientHeight+2')
        await page.locator('[data-asset="E"]').click()
        await expect(page.get_by_text('Crew → Water works · model route',exact=True)).to_be_visible()
        await expect(page.locator('[data-route-distance]')).to_contain_text('1,021 ft')
        await page.screenshot(path=str(OUT/'fireguard-minimal-desktop.png'),full_page=True)
        await page.get_by_role('button',name='Send → Water',exact=True).click()
        await expect(page.locator('p').filter(has_text='Simulated crew · Moving')).to_be_visible()
        initial=await export(page)
        await page.get_by_role('button',name='Step',exact=True).click()
        await expect(page.locator('p').filter(has_text=f"Paused · step {initial['simulation_step']+1}")).to_be_visible()
        moving=await export(page)
        assert moving['simulation_step']==initial['simulation_step']+1
        assert moving['crew']['position']!=initial['crew']['position']
        await page.get_by_role('button',name='Reset',exact=True).click()
        await expect(page.locator('p').filter(has_text='Simulated crew · At staging')).to_be_visible()
        await page.locator('[data-hydrant="H3"]').click()
        await expect(page.get_by_text('Crew → H3 hydrant · model route',exact=True)).to_be_visible()
        assert all('Unverified' in h['supply'] for h in (await export(page))['hydrants'])
        print('PASS: one desktop screen, curved roads, US point-to-point distance, hydrant selection and crew movement',flush=True)

        await page.get_by_text('AI dispatch',exact=True).click()
        await expect(page.locator('[data-truck]')).to_have_count(2)  # trucks 2 and 3 beside truck 1
        await expect(page.locator('p').filter(has_text='AI · Truck')).to_be_visible(timeout=30000)
        await page.wait_for_timeout(6000)
        await idle(page)
        assert await page.get_by_role('main').evaluate('(e)=>e.scrollHeight<=e.clientHeight+2')
        fleet=(await export(page))['crew']['fleet']
        assert len(fleet)==3 and len({tuple(c['station']) for c in fleet})==3
        if await page.get_by_role('button',name='Pause',exact=True).count():
            await page.get_by_role('button',name='Pause',exact=True).click()
            await idle(page)
        await page.get_by_text('AI dispatch',exact=True).click()
        await idle(page)
        await page.get_by_role('button',name='Reset',exact=True).click()
        await expect(page.locator('p').filter(has_text='Simulated crew · At staging')).to_be_visible()
        print('PASS: three AI trucks on one screen, each from its own station',flush=True)

        await page.locator('[data-asset="E"]').click()
        await expect(page.get_by_text('Crew → Water works · model route',exact=True)).to_be_visible()
        await page.get_by_role('button',name='Settings',exact=True).click()
        await choose(page,'Closed roads','South road')
        await page.keyboard.press('Escape')
        await page.keyboard.press('Escape')
        await idle(page)
        detour=await export(page)
        route_row=next(r for r in detour['assessment'] if r['Asset']=='Water works')
        assert route_row['Model route distance (ft)']>1021
        await page.get_by_role('button',name='Settings',exact=True).click()
        await choose(page,'Closed roads','East access')
        await page.keyboard.press('Escape');await page.keyboard.press('Escape')
        await idle(page)  # the closure rerun must finish before the badge is read
        await expect(page.get_by_text('No model route',exact=False)).to_be_visible()
        await expect(page.get_by_role('button',name='Send → Water',exact=True)).to_be_disabled()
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
        assert payload['strategy']=='ga' and payload['budget']==8,payload['strategy']
        assert payload['scenario']['wind_direction_deg']==180
        await page.get_by_role('button',name='Compare',exact=True).click()
        dialog=page.get_by_role('dialog')
        await dialog.get_by_role('button',name='Run comparison',exact=True).click()
        await expect(dialog.get_by_test_id('stDataFrame')).to_be_visible(timeout=120000)
        await close_dialog(page)
        payload=await export(page)
        assert payload['strategy']=='ga' and len(payload['comparison'])==3
        assert all('Fuel ignited (%)' in r for r in payload['comparison'])
        print('PASS: atomic settings, optimization/export consistency and comparison preserving the plan',flush=True)

        await edit_mode(page,'Buildings')
        asset=page.locator('[data-asset="A"]')
        box=await asset.bounding_box()
        map_box=await page.locator('svg[aria-label="Synthetic fire model map"]').bounding_box()
        await page.mouse.move(box['x']+box['width']/2,box['y']+8)
        await page.mouse.down()
        await page.mouse.move(map_box['x']+42.5/48*map_box['width'],map_box['y']+24.5/34*map_box['height'],steps=15)
        await page.mouse.up()
        await expect(asset).to_have_attribute('data-x','42',timeout=15000)
        payload=await export(page)
        assert payload['assets'][0]['cell']==[42,24]
        assert payload['strategy']=='none' and payload['tick']==0
        await edit_mode(page,'Fire start')
        previous=await click_cell(page,9,10)
        await expect(page.locator('svg[aria-label="Synthetic fire model map"]')).not_to_have_attribute('data-revision',previous)
        await edit_mode(page,'Crew start')
        previous=await click_cell(page,43,10)
        await expect(page.locator('svg[aria-label="Synthetic fire model map"]')).not_to_have_attribute('data-revision',previous)
        await edit_mode(page,'Crew end')
        await click_cell(page,34,24)
        await expect(page.get_by_text('Crew → Map destination · model route',exact=True)).to_be_visible()
        await expect(page.locator('[data-destination]')).to_be_visible()
        await expect(page.get_by_role('button',name='Send → map pin',exact=True)).to_be_enabled()
        await page.get_by_role('button',name='Send → map pin',exact=True).click()
        await expect(page.locator('p').filter(has_text='Simulated crew · Moving')).to_be_visible()
        payload=await export(page)
        assert payload['scenario']['ignition_cells']==[[9,10]]
        assert payload['crew']['start']!=[44,28]
        assert payload['crew']['target'] is not None
        assert payload['demo_scale_feet_per_cell']==100
        assert 'Synthetic' in payload['notice'] and 'not safety-verified' in payload['notice']
        await page.screenshot(path=str(OUT/'fireguard-interactive-desktop.png'),full_page=True)
        await page.get_by_role('button',name='Step',exact=True).click()
        await expect(page.locator('p').filter(has_text=f"Paused · step {payload['simulation_step']+1}")).to_be_visible()
        advanced=await export(page)
        assert advanced['simulation_step']==payload['simulation_step']+1
        assert advanced['crew']['position']!=payload['crew']['position']
        await page.get_by_role('button',name='Play',exact=True).click()
        await expect(page.get_by_role('button',name='Pause',exact=True)).to_be_visible()
        await page.get_by_role('button',name='Pause',exact=True).click()
        await idle(page)
        print('PASS: drag relocation, selected fire origin, selected crew start/end, recalculated distance and playback',flush=True)
        await page.set_viewport_size({'width':390,'height':844})
        assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth+2')
        assert not errors,errors
        await browser.close()


if __name__=='__main__':
    asyncio.run(main())
