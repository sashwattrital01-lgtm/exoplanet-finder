"""Capture docs/assets/dashboard.png from a locally running console (dev utility).

Start the app first, then run with a Python environment that has Playwright:

    uv run --locked streamlit run app.py --server.headless true
    python scripts/capture_screenshot.py
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8501"
OUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "dashboard.png"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1480, "height": 1000}, device_scale_factor=1)
        page.goto(URL, wait_until="networkidle", timeout=90000)
        page.wait_for_selector(".topbar", timeout=90000)
        page.locator(".js-plotly-plot").first.wait_for(timeout=90000)
        dismiss = page.get_by_text("Don't show again", exact=True)
        if dismiss.count():
            dismiss.first.click()
            page.wait_for_timeout(800)
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(600)
        page.screenshot(path=str(OUT))
        page.get_by_role("tab", name="Recovery").click()
        page.get_by_text("Inspect the fit", exact=True).wait_for(timeout=90000)
        page.locator('[data-testid="stDataFrame"]').first.wait_for(timeout=90000)
        page.wait_for_timeout(750)
        page.screenshot(path=str(OUT.with_name("recovery.png")))
        browser.close()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
