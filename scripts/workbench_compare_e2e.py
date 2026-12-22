#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright"]
# ///
"""Check Compare's controls before and after each response in a real browser.

Build markitai-cli first. The isolated server serves its embedded UI. Playwright
supplies a synthetic conversion and holds each response until we have measured
the previous state. No page is fetched from the web.

    uv run scripts/workbench_compare_e2e.py [--bin PATH] [--browser chromium|chrome|webkit]
"""

import argparse
import asyncio
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from playwright.async_api import Browser, Page, Route, async_playwright

from website_shots import ROOT, start_server, stop_server

ORIGINAL = "/api/jobs/j/items/i/original"
URL = "https://example.test/guide"
STAMP = "2026-01-01T00:00:00Z"
ITEM = dict(item_id="i", name=URL, kind="url", status="done", output="guide.md",
            finished_at=STAMP, llm_enhanced=True, operation="convert", skipped=False, warnings=[], models=[])
JOB = dict(job_id="j", status="done", created_at=STAMP, finished_at=STAMP, total=1, done=1,
           failed=0, skipped=0, llm_enhanced=1, names_preview=[URL], kinds_preview=["url"], items=[ITEM], options={})


async def positions(page: Page) -> dict:
    return await page.evaluate("""async () => {
        await document.fonts.ready;
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        const boxes = {};
        for (const selector of ['.orig-head button[aria-pressed]:not(.pdfv-panel-btn):not(.orig-views button)',
                                '.orig-head a', '.viewer-copy', '.viewer-bar']) {
            const box = document.querySelector(selector)?.getBoundingClientRect();
            if (!box?.width) throw Error('Missing control: ' + selector);
            boxes[selector] = [box.x, box.y, box.width, box.height];
        }
        const files = document.querySelector('#peek-tab-files');
        const preview = document.querySelector('#peek-tab-preview');
        const count = files.querySelector('.tab-count');
        const filesBox = files.getBoundingClientRect();
        const previewBox = preview.getBoundingClientRect();
        if (!filesBox.width || !previewBox.width) throw Error('Missing peek tabs');
        const range = document.createRange();
        range.selectNodeContents(document.createTreeWalker(files, NodeFilter.SHOW_TEXT).nextNode());
        const label = range.getBoundingClientRect();
        const tabBoxes = {
            '#peek-tab-preview': [previewBox.x, previewBox.y, previewBox.width, previewBox.height],
            '#peek-tab-files': [filesBox.x, filesBox.y, filesBox.width, filesBox.height],
            filesLabel: [label.x, label.y],
        };
        if (getComputedStyle(count).visibility === 'visible') {
            range.selectNodeContents(count);
            const digits = range.getBoundingClientRect();
            const borderLeft = parseFloat(getComputedStyle(files).borderLeftWidth) || 0;
            const leftPad = label.left - (filesBox.left + borderLeft);
            const rightPad = filesBox.right - digits.right;
            const gap = digits.left - label.right;
            if (gap < 3 || gap > 7 || digits.right > filesBox.right || Math.abs(leftPad - rightPad) > 1.5)
                throw Error('Files count spacing: ' + JSON.stringify({ leftPad, gap, rightPad }));
        }
        for (const bar of document.querySelectorAll('.orig-head,.viewer-bar')) {
            for (const group of bar.querySelectorAll('.seg')) {
                if (group.scrollWidth > group.clientWidth + 1) throw Error('Clipped: ' + group.textContent);
            }
            const buttons = [...bar.querySelectorAll('button,input,a')].filter(b => b.offsetWidth);
            for (const button of buttons) {
                const r = button.getBoundingClientRect();
                if (r.right > bar.getBoundingClientRect().right || r.left < bar.getBoundingClientRect().left)
                    throw Error('Outside toolbar: ' + button.outerHTML);
                for (const other of buttons) {
                    if (button === other) continue;
                    const b = other.getBoundingClientRect();
                    if (r.left < b.right && r.right > b.left && r.top < b.bottom && r.bottom > b.top)
                        throw Error('Overlapping controls: ' + button.outerHTML + other.outerHTML);
                }
            }
        }
        return { toolbar: boxes, tabs: tabBoxes };
    }""")


async def check(browser: Browser, base: str, locale: str, width: int, pdf: bool) -> None:
    page = await browser.new_page(viewport={"width": width, "height": 850}, locale=locale, reduced_motion="reduce")
    await page.add_init_script(f"""if (window === window.top) {{
        localStorage.setItem('markitai.lang', '{locale}');
        localStorage.setItem('markitai.peek', 'full');
        Object.defineProperty(navigator, 'clipboard', {{value: {{writeText: async text => window.copied = text}}}});
    }}""")
    result, original, capture, styles = (asyncio.Event() for _ in range(4))
    paths = ["guide.md", "guide.llm.md"] + ([f"{n}.png" for n in range(100)] if pdf else [])
    result_queries = []

    async def respond(route: Route) -> None:
        path = urlsplit(route.request.url).path
        if path == "/api/history":
            await route.fulfill(json=[JOB])
        elif path == "/api/jobs/j":
            await route.fulfill(json=JOB)
        elif path.endswith("/result"):
            result_queries.append(urlsplit(route.request.url).query)
            await result.wait()
            await route.fulfill(json=dict(name=URL, variant="base", markdown="# Guide", truncated=False,
                                          artifacts=[dict(relpath=name, size=10) for name in paths]))
        elif path == ORIGINAL:
            await original.wait()
            await route.fulfill(json=dict(kind="none", name=URL, reason="not_kept", pages=[], page_count=0))
        elif path == ORIGINAL + "/capture":
            await capture.wait()
            await route.fulfill(json=dict(kind="pdf" if pdf else "html", name=URL, size=12345,
                                          view=None if pdf else ORIGINAL + "/view", download=None,
                                          pages=[dict(width=612, height=792)], page_count=1, text_layer=False))
        elif path == ORIGINAL + "/view":
            await route.fulfill(body="<h1>Guide</h1>", content_type="text/html")
        elif path == "/ui/pdf-viewer.css":
            await styles.wait()
            await route.continue_()
        elif "/pages/" in path:
            await route.fulfill(body='<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>',
                                content_type="image/svg+xml")
        else:
            await route.continue_()

    await page.route("**/api/**", respond)
    await page.route("**/ui/pdf-viewer.css*", respond)
    await page.goto(f"{base}/jobs?sel=j/i&view=compare", wait_until="domcontentloaded")
    await page.locator(".orig-head").wait_for()
    initial = await positions(page)
    settled_tabs = None
    count = page.locator("#peek-tab-files .tab-count")
    assert not await count.is_visible()
    for release, selector in [
        (result, ".viewer-side .seg"),
        (original, ".orig-capturing"),
        (capture, ".pdfv" if pdf else ".orig-frame"),
        (styles, ".pdfv-zoom-btn" if pdf else ".orig-views"),
    ]:
        release.set()
        await page.locator(selector).wait_for()
        current = await positions(page)
        assert current["toolbar"] == initial["toolbar"], (locale, width, selector, initial["toolbar"], current["toolbar"])
        if not original.is_set():
            assert not await count.is_visible(), (locale, width, "partial file count")
            assert current["tabs"] == initial["tabs"], (locale, width, selector, initial["tabs"], current["tabs"])
        else:
            # On-demand Compare capture is preview-only: Files count settles as soon as result + original
            # arrive and never mutates when Compare capture finishes.
            assert await count.is_visible() and await count.inner_text() == str(len(paths))
            if len(paths) < 10:
                assert current["tabs"] == initial["tabs"], (locale, width, selector, initial["tabs"], current["tabs"])
            elif settled_tabs is None:
                settled_tabs = current["tabs"]
            else:
                assert current["tabs"] == settled_tabs, (locale, width, selector, settled_tabs, current["tabs"])
    assert result_queries == [""], result_queries
    await page.locator(".viewer-copy").click()
    await page.locator(".viewer-copy.is-copied").wait_for()
    assert await page.evaluate("window.copied") == "# Guide"
    after_copy = await positions(page)
    assert after_copy["toolbar"] == initial["toolbar"], (locale, width, "copy")
    assert after_copy["tabs"] == (settled_tabs or initial["tabs"]), (locale, width, "copy tabs")
    if pdf:
        zoom = page.locator(".pdfv-zoom-btn")
        before = await zoom.bounding_box()
        await zoom.click()
        await page.locator(".pdfv-menu [role=menuitemradio]").nth(1).click()
        assert await zoom.bounding_box() == before, (locale, width, "fit page")
    await page.locator("#peek-tab-files").click()
    await page.locator(".file-list:visible").wait_for()
    assert await page.locator(".file-list:visible li").count() == int(await count.inner_text()) == len(paths)
    await page.close()
    print(f"{locale} {width} {'pdf' if pdf else 'web'}: stable")


async def check_preview_then_compare(browser: Browser, base: str, kept_original: bool) -> None:
    """Opening Preview first then switching to Compare must keep Files count constant."""
    page = await browser.new_page(viewport={"width": 1280, "height": 850}, locale="zh", reduced_motion="reduce")
    await page.add_init_script("""if (window === window.top) {
        localStorage.setItem('markitai.lang', 'zh');
        localStorage.setItem('markitai.peek', 'full');
    }""")
    paths = ["guide.md"]
    expected = len(paths) + (1 if kept_original else 0)

    async def respond(route: Route) -> None:
        path = urlsplit(route.request.url).path
        if path == "/api/history":
            await route.fulfill(json=[JOB])
        elif path == "/api/jobs/j":
            await route.fulfill(json=JOB)
        elif path.endswith("/result"):
            await route.fulfill(json=dict(name=URL, variant="base", markdown="# Guide", truncated=False,
                                          artifacts=[dict(relpath=name, size=10) for name in paths]))
        elif path == ORIGINAL:
            if kept_original:
                await route.fulfill(json=dict(kind="html", name=URL, size=12345,
                                              view=ORIGINAL + "/view", download=ORIGINAL + "/file",
                                              pages=[], page_count=0, text_layer=False, reason=None))
            else:
                await route.fulfill(json=dict(kind="none", name=URL, reason="not_kept", download=None, view=None,
                                              pages=[], page_count=0, text_layer=False))
        elif path == ORIGINAL + "/capture":
            await route.fulfill(json=dict(kind="html", name=URL, size=12345,
                                          view=ORIGINAL + "/view", download=None,
                                          pages=[], page_count=0, text_layer=False, reason=None))
        elif path == ORIGINAL + "/view":
            await route.fulfill(body="<h1>Guide</h1>", content_type="text/html")
        else:
            await route.continue_()

    await page.route("**/api/**", respond)
    await page.goto(f"{base}/jobs?sel=j/i&view=preview", wait_until="domcontentloaded")
    count = page.locator("#peek-tab-files .tab-count:not(.is-pending)")
    await count.wait_for()
    assert await count.inner_text() == str(expected)
    await page.locator("#peek-tab-compare").click()
    await page.locator(".orig-frame").wait_for()
    assert await count.inner_text() == str(expected)
    await page.locator("#peek-tab-files").click()
    await page.locator(".file-list:visible").wait_for()
    assert await page.locator(".file-list:visible li").count() == expected
    await page.close()
    print(f"zh preview->compare kept={kept_original}: count={expected} stable")


async def run(base: str, engine: str) -> None:
    async with async_playwright() as playwright:
        browser = (await playwright.chromium.launch(channel="chrome") if engine == "chrome"
                   else await getattr(playwright, engine).launch())
        for locale, width, pdf in [("zh", 1500, False), ("ja", 390, False), ("en", 1080, True),
                                   ("ja", 320, True), ("ja", 1500, True)]:
            await check(browser, base, locale, width, pdf)
        await check_preview_then_compare(browser, base, kept_original=False)
        await check_preview_then_compare(browser, base, kept_original=True)
        await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "target/debug/markitai")
    parser.add_argument("--browser", choices=["chromium", "chrome", "webkit"], default="chromium")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mk-compare-") as tmp:
        server, base = start_server(args.bin, Path(tmp) / "home", Path(tmp) / "server.log")
        try:
            asyncio.run(run(base, args.browser))
        finally:
            stop_server(server)
