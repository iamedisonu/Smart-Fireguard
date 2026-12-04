"""Exercise live truck animation, pause invariance and route controls."""
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright, expect

from browser_response import URL, OUT, idle, export, resume_until_advanced


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        context = await browser.new_context(viewport={'width':1366,'height':768},
                                            record_video_dir=str(OUT/'readiness-20261202/video'),
                                            record_video_size={'width':1366,'height':768})
        page = await context.new_page()
        errors = []
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(URL)
        await expect(page.get_by_role('button',name='Play',exact=True)).to_be_visible(timeout=60000)
        await idle(page)
        await page.get_by_role('button',name='Settings',exact=True).click()
        await page.get_by_role('group',name='Vehicle pace (ft / model step)',exact=True).get_by_role('slider').focus()
        await page.keyboard.press('End')
        await page.keyboard.press('Escape')
        payload = await export(page)
        # Optimize owns routing: A* (same routes as Dijkstra, ~2x faster) to the quickest arrival.
        assert payload['routing']['algorithm']=='astar'
        assert payload['routing']['objective']=='travel'
        assert payload['routing']['vehicle_feet_per_model_step']==1600  # End = fastest pace
        await page.get_by_role('button',name='Play',exact=True).click()
        # Keep polling faster than the 600ms animation, and resolve the locator
        # again across Streamlit component replacement on each rerun.
        for _ in range(450):
            if await page.locator('[data-crew]').get_attribute('data-animating') == 'true':
                break
            await page.wait_for_timeout(100)
        else:
            raise AssertionError('No truck animation observed within 45 seconds')
        await page.get_by_role('button',name='Pause',exact=True).click()
        await idle(page)
        paused = await export(page)
        await page.wait_for_timeout(2200)
        again = await export(page)
        assert paused['crew']==again['crew']
        assert paused['simulation_step']==again['simulation_step']
        await page.locator('[data-asset="E"]').click()
        await idle(page)
        preview = (await export(page))['crew']
        # Refilling at a hydrant is a valid continuation of a fire response.
        # A preview selection must preserve whichever mission was paused.
        assert preview['destination']==paused['crew']['destination']
        assert preview['target']==paused['crew']['target']
        await resume_until_advanced(page,paused['simulation_step'])
        stepped = await export(page)
        assert stepped['simulation_step']>paused['simulation_step']
        await page.screenshot(path=str(OUT/'readiness-20261202/verified-motion.png'),full_page=True)
        assert not errors,errors
        await context.close()
        video = await page.video.path()
        Path(video).rename(OUT/'readiness-20261202/fireguard-demo.webm')
        await browser.close()
        print('PASS: route algorithm/objective/pace, live road animation, pause invariance, mission vs preview and automatic playback')


if __name__=='__main__':
    asyncio.run(main())
