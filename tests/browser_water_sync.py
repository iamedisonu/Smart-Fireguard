"""Deterministic real-component check of truck arrivals, spray and wet history."""
import asyncio
import os
from pathlib import Path
import socket
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen

from playwright.async_api import async_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


async def main():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT/'src')
    log = (ROOT/'reports/water-animation-fixture.log').open('w')
    server = subprocess.Popen([sys.executable,'-m','streamlit','run',str(ROOT/'tests/fixtures/water_animation_app.py'),
                               '--server.address=127.0.0.1',f'--server.port={port}','--server.headless=true'],
                              cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            try:
                with urlopen(url+'/_stcore/health',timeout=.3) as response:
                    if response.read()==b'ok':break
            except (URLError,TimeoutError):pass
            await asyncio.sleep(.1)
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            page = await browser.new_page(viewport={'width':1366,'height':900})
            errors = []
            page.on('pageerror',lambda e:errors.append(str(e)))
            await page.goto(url)
            await expect(page.locator('[data-vehicle]')).to_have_count(3,timeout=60000)
            await page.get_by_role('button',name='Apply water',exact=True).click()
            await expect(page.locator('[data-vehicle][data-animating="true"]')).to_have_count(3)
            await expect(page.locator('[data-fire-before-arrival]:visible')).to_have_count(3)
            effects = page.locator('[data-active-spray],[data-wet-arrival]')
            assert await effects.evaluate_all('(nodes)=>nodes.every(n=>getComputedStyle(n).visibility==="hidden")')
            await expect(page.locator('[data-vehicle][data-animating="false"]')).to_have_count(3)
            await expect(page.locator('[data-fire-before-arrival]:visible')).to_have_count(0)
            await expect(page.locator('[data-active-spray]')).to_have_count(3)
            assert await page.locator('[data-active-spray]').evaluate_all('''nodes=>nodes.every(spray=>{
              const crew=spray.closest('[data-vehicle]');
              return crew && crew.dataset.vehicle===spray.dataset.activeSpray &&
                crew.dataset.cx===spray.dataset.originX && crew.dataset.cy===spray.dataset.originY &&
                Number(crew.dataset.water)>0 && getComputedStyle(spray).visibility==='visible';
            })''')
            await page.get_by_role('button',name='Redraw',exact=True).click()
            await page.wait_for_timeout(100)
            await expect(page.locator('[data-vehicle][data-animating="true"]')).to_have_count(0)
            await page.get_by_role('button',name='Pause',exact=True).click()
            await expect(page.locator('[data-active-spray]')).to_have_count(0)
            await page.get_by_role('button',name='Move without water',exact=True).click()
            await expect(page.locator('[data-wet-history]')).to_have_count(1)
            await expect(page.locator('[data-vehicle][data-animating="false"]')).to_have_count(3)
            await expect(page.locator('[data-active-spray]')).to_have_count(0)
            await page.get_by_role('button',name='Reset',exact=True).click()
            await expect(page.locator('[data-wet-history],[data-wet-arrival],[data-active-spray]')).to_have_count(0)
            assert not errors,errors
            await browser.close()
            print('PASS: three synchronized arrivals, source-owned spray, no replay on redraw, no spray while moving/paused, wet history and reset')
    finally:
        server.terminate()
        server.wait(timeout=10)
        log.close()


if __name__=='__main__':
    asyncio.run(main())
