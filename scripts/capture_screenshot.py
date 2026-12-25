from playwright.sync_api import sync_playwright

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1480, "height": 1000}, device_scale_factor=1)
    page.goto("http://127.0.0.1:8501", wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(3000)
    dismiss = page.get_by_text("Don't show again", exact=True)
    if dismiss.count():
        dismiss.click()
    page.wait_for_timeout(1000)
    page.screenshot(path="docs/assets/dashboard.png", full_page=True)
    browser.close()
