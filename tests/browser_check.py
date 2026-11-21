"""Measure the portable release in Chromium. Requires playwright and psutil."""
import argparse
import asyncio
from contextlib import suppress
import json
from pathlib import Path
import socket
import subprocess
from time import perf_counter
from urllib.request import urlopen

from playwright.async_api import async_playwright
import psutil


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def select(page, label, option):
    field = page.get_by_test_id("stSelectbox").filter(has=page.get_by_text(label, exact=True))
    combo = field.get_by_role("combobox")
    await combo.click()
    await combo.fill(option)
    await page.get_by_role("option", name=option, exact=True).click()


async def tab(page, label):
    await page.get_by_role("tab", name=label, exact=True).click()


async def check_page(page, identity):
    await page.get_by_role("heading", name="India Trending Replay").wait_for()
    await page.get_by_text(f"Release · {identity}", exact=True).wait_for()
    assert not await page.get_by_test_id("stException").count()


async def responsive(browser, url, identity, width, evidence):
    context = await browser.new_context(viewport={"width": width, "height": 940},
                                        reduced_motion="reduce")
    page = await context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    await page.goto(url, wait_until="domcontentloaded")
    await check_page(page, identity)
    await page.get_by_text("Screen previews and trailer commentary", exact=True).first.wait_for()
    await page.get_by_text("Comparison weeks", exact=False).wait_for()
    await page.screenshot(path=evidence / f"radar-{width}.png")
    widths = {}
    for name, expected in (
        ("Trend Radar", "Topic history"),
        ("Persistence Replay", "Score factors"),
        ("Methods", "Archive coverage and source audit"),
    ):
        await tab(page, name)
        await page.get_by_role("heading", name=expected, exact=True).wait_for()
        await page.get_by_test_id("stPlotlyChart").first.locator(".js-plotly-plot").wait_for()
        page_width = await page.evaluate("document.documentElement.scrollWidth")
        assert page_width <= width + 1, f"Horizontal page overflow at {width}px on {name}: {page_width}px"
        await check_page(page, identity)
        widths[name] = page_width
    assert not errors, errors
    await context.close()
    return widths


async def warm_session(page, index, start, seconds, errors, durations):
    await asyncio.sleep(index * .19)
    sequence = 0
    while perf_counter() < start + seconds:
        started = perf_counter()
        if sequence % 2 == 0:
            await select(page, "Category", "Documentary")
            await page.get_by_text("This category has no historical evaluation cases.").wait_for()
        else:
            await select(page, "Category", "Gaming")
            await page.get_by_text("Limited category validation", exact=True).wait_for()
            await page.get_by_role("heading", name="Score factors", exact=True).wait_for()
            await page.get_by_test_id("stPlotlyChart").first.locator(".js-plotly-plot").wait_for()
        durations[index].append(perf_counter() - started)
        if await page.get_by_test_id("stException").count():
            errors.append(f"Session {index}: Streamlit exception")
        sequence += 1
        await asyncio.sleep(min(2.5, max(0, start + seconds - perf_counter())))


async def run(args, server, url, identity):
    deadline = perf_counter() + 45
    while perf_counter() < deadline:
        if server.poll() is not None:
            raise RuntimeError("Streamlit exited before startup")
        try:
            with urlopen(url + "/_stcore/health", timeout=1):
                break
        except OSError:
            await asyncio.sleep(.25)
    else:
        raise RuntimeError("Streamlit startup timed out")

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=args.browser, headless=True)
        widths = {str(width): await responsive(browser, url, identity, width, args.evidence)
                  for width in (390, 1440)}
        print(json.dumps({"release_id": identity, "browser_viewports": widths}), flush=True)
        if args.seconds == 0:
            return
        errors, pages, durations = [], [], [[] for _ in range(5)]
        for _ in range(5):
            context = await browser.new_context(viewport={"width": 1000, "height": 840},
                                                reduced_motion="reduce")
            page = await context.new_page()
            page.set_default_timeout(60_000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            await page.goto(url, wait_until="domcontentloaded")
            await check_page(page, identity)
            await tab(page, "Persistence Replay")
            await page.get_by_role("heading", name="Score factors").wait_for()
            page.set_default_timeout(15_000)
            pages.append(page)
        start = perf_counter()
        process = psutil.Process(server.pid)
        peak = 0

        async def memory():
            nonlocal peak
            while perf_counter() < start + args.seconds and not errors:
                rss = 0
                for item in [process, *process.children(recursive=True)]:
                    with suppress(psutil.NoSuchProcess):
                        rss += item.memory_info().rss
                peak = max(peak, rss)
                await asyncio.sleep(.5)

        async def checked(index, page):
            try:
                await warm_session(page, index, start, args.seconds, errors, durations)
            except Exception as error:
                errors.append(f"Session {index}: {' '.join(str(error).splitlines()[:4])}")

        await asyncio.gather(memory(), *(checked(index, page) for index, page in enumerate(pages)))
        latencies = sorted(value for series in durations for value in series)
        percentile = latencies[max(0, (95*len(latencies)+99)//100-1)] if latencies else None
        passed = (not errors and percentile is not None and percentile < 2
                  and peak < args.local_memory_mib * 1024**2 and min(map(len, durations)) > 0)
        result = {"release_id": identity, "browser_viewports": widths, "sessions": len(pages),
                  "duration_seconds": round(perf_counter()-start, 3), "interactions": list(map(len, durations)),
                  "p95_seconds": percentile, "peak_server_rss_mib": peak/1024**2,
                  "local_allowance_mib": args.local_memory_mib, "errors": errors, "passed": passed}
        (args.evidence / "browser-results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
        assert passed, "Warm interaction gate failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portable", type=Path)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--browser", required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--local-memory-mib", type=int, default=1024)
    args = parser.parse_args()
    args.portable = args.portable.resolve()
    args.evidence.mkdir(parents=True, exist_ok=True)
    assert not (args.portable / "data").exists() and not (args.portable / ".scratch").exists()
    identity = json.loads((args.portable / "artifacts/current.json").read_text())["release_id"]
    port = free_port()
    with (args.evidence / "server.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(
            [str(args.python.resolve()), "-m", "streamlit", "run", "app.py", "--server.headless", "true",
             "--server.port", str(port), "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false"],
            cwd=args.portable, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            asyncio.run(run(args, server, f"http://127.0.0.1:{port}", identity))
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    main()
