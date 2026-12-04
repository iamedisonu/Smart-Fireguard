"""Demonstrate visible property values, damage persistence and destroyed value."""
import asyncio
import os
import re
from pathlib import Path
from playwright.async_api import async_playwright,expect

URL=os.environ.get('FIREGUARD_URL','http://127.0.0.1:8765')
OUT=Path(__file__).resolve().parents[1]/'reports'


async def place(page,mode,x,y):
    await page.get_by_role('radio',name=mode,exact=True).click()
    await expect(page.get_by_test_id('stApp')).to_have_attribute('data-test-script-state','notRunning',timeout=60000)
    svg=page.locator('svg[aria-label="Synthetic fire model map"]')
    await expect(svg).to_have_css('cursor','crosshair')
    await expect(svg.locator(':scope > g[pointer-events="none"] > text').last).to_have_text('F' if mode=='Fire start' else 'S')
    point=await svg.evaluate('(svg,p)=>{const q=new DOMPoint((p[0]+.5)*20,(p[1]+.5)*16).matrixTransform(svg.getScreenCTM());return [q.x,q.y]}',[x,y])
    await page.mouse.click(*point)
    if mode=='Crew start':
        await expect(page.get_by_role('radio',name='Truck 2',exact=True)).to_be_checked()
        await page.get_by_role('radio',name='Inspect',exact=True).click()
    await expect(page.get_by_role('radio',name='Inspect',exact=True)).to_be_checked()


async def main():
    OUT.mkdir(exist_ok=True)
    async with async_playwright() as p:
        browser=await p.chromium.launch()
        page=await browser.new_page(viewport={'width':1366,'height':768})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(URL)
        await expect(page.locator('[data-asset]')).to_have_count(12,timeout=60000)
        assert await page.locator('[data-asset][data-value]').count()==12
        for asset in await page.locator('[data-asset]').all():
            await expect(asset.locator('text').filter(has_text=re.compile(r'^\$[\d.]+M$'))).to_be_visible()
        await expect(page.get_by_text('Destroyed value: $0',exact=True)).to_be_visible()
        await expect(page.get_by_text('Total asset value: $83,900,000',exact=True)).to_be_visible()
        await expect(page.get_by_text('Total loss (estimate): $0',exact=True)).to_be_visible()
        await expect(page.get_by_text('Repairs (estimate): $0',exact=True)).to_be_visible()
        # Start directly on Asset 1, with a truck in real hose reach.
        await place(page,'Fire start',22,16)
        await expect(page.locator('[data-asset="A"]')).to_have_attribute('data-value','12500000')
        await expect(page.get_by_text('Repairs (estimate): $4,167,000',exact=True)).to_be_visible()
        await expect(page.locator('[data-asset="A"] [data-building-flames]')).to_be_visible()
        await page.screenshot(path=str(OUT/'home-burning.png'),full_page=True)
        await place(page,'Crew start',24,16)
        await page.get_by_role('button',name='Play',exact=True).click()
        await expect(page.locator('p').filter(has_text='Fire out · step')).to_be_visible(timeout=30000)
        await expect(page.get_by_role('button',name='Play',exact=True)).to_be_disabled()
        await expect(page.locator('[data-active-spray]')).to_have_count(0)
        await expect(page.locator('[data-asset="A"]')).to_have_attribute('data-damage','Damaged')
        await expect(page.locator('[data-asset="A"] [data-building-scarring]')).to_be_visible()
        await expect(page.locator('[data-asset="A"] [data-building-flames]')).to_have_count(0)
        await expect(page.get_by_text('Repairs (estimate): $4,167,000',exact=True)).to_be_visible()
        await expect(page.get_by_text('Total loss (estimate): $4,167,000',exact=True)).to_be_visible()
        await expect(page.get_by_text('Destroyed value: $0',exact=True)).to_be_visible()
        await expect(page.locator('[data-asset="A"]')).to_have_attribute('data-value','12500000')
        await page.screenshot(path=str(OUT/'asset-damaged-rescued.png'),full_page=True)
        # Move the truck away; a wet-fuel scenario isolates destruction at Asset 7.
        field=page.get_by_role('spinbutton',name='Fuel moisture (%)',exact=True)
        await field.fill('100');await field.press('Enter');await expect(field).to_have_value('100')
        await page.get_by_role('radio',name='Crew start',exact=True).click()
        await page.get_by_role('radio',name='Truck 1',exact=True).click()
        svg=page.locator('svg[aria-label="Synthetic fire model map"]')
        point=await svg.evaluate('(svg)=>{const q=new DOMPoint(44.5*20,28.5*16).matrixTransform(svg.getScreenCTM());return [q.x,q.y]}')
        await page.mouse.click(*point)
        await expect(page.get_by_role('radio',name='Truck 2',exact=True)).to_be_checked()
        await page.get_by_role('radio',name='Inspect',exact=True).click()
        await expect(page.get_by_test_id('stApp')).to_have_attribute('data-test-script-state','notRunning',timeout=60000)
        await place(page,'Fire start',16,11)
        await page.get_by_role('button',name='Play',exact=True).click()
        await expect(page.get_by_text('Destroyed value: $10,800,000',exact=True)).to_be_visible(timeout=30000)
        await expect(page.locator('[data-asset="G"]')).to_have_attribute('data-value','10800000')
        await expect(page.get_by_text('Repairs (estimate): $0',exact=True)).to_be_visible()
        await expect(page.get_by_text('Total loss (estimate): $10,800,000',exact=True)).to_be_visible()
        await expect(page.locator('[data-asset="G"]')).to_have_attribute('data-damage','Destroyed')
        await expect(page.locator('[data-asset="G"] [data-building-ruins]')).to_be_visible()
        await expect(page.locator('[data-asset="G"] [data-standing-building]')).to_have_count(0)
        await expect(page.locator('[data-asset="G"]').get_by_text('Destroyed',exact=True)).to_be_visible()
        await page.screenshot(path=str(OUT/'asset-destroyed-value.png'),full_page=True)
        assert await page.evaluate('document.documentElement.scrollHeight<=innerHeight+5')
        await page.get_by_role('button',name='Reset',exact=True).click()
        await expect(page.locator('[data-asset="G"] [data-building-ruins]')).to_have_count(0)
        await expect(page.locator('[data-asset="G"] [data-building-flames]')).to_be_visible()
        await expect(page.get_by_text('Destroyed value: $0',exact=True)).to_be_visible()
        assert not errors,errors
        await browser.close()
    print('PASS: burning flames, rescued charred home, collapsed ruins, persistent damage values, reset restores buildings; one screen')


if __name__=='__main__':
    asyncio.run(main())
