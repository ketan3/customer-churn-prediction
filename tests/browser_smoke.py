"""Browser check against a running Streamlit instance using the demo accounts."""
from playwright.sync_api import sync_playwright, expect


def run():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(30000)
        page.goto("http://127.0.0.1:8501")
        page.get_by_role("tab", name="AI assistant", exact=True).click()
        expect(page.get_by_text("Retention assistant", exact=True).first).to_be_visible(timeout=20000)
        expect(page.get_by_text("Flagged for review at 72.1%", exact=False).first).to_be_visible()
        page.get_by_text("Risk explanation", exact=True).first.click()
        page.get_by_text("Ask the batch", exact=True).last.click()
        page.get_by_placeholder("Budget or risk question").fill("Who should I contact first?")
        page.get_by_role("button", name="Ask", exact=True).click()
        expect(page.get_by_text("prioritize 2 of 2 flagged accounts", exact=False).first).to_be_visible(timeout=15000)
        expect(page.locator('[data-testid="stException"]')).to_have_count(0)
        browser.close()


if __name__ == "__main__":
    run()
