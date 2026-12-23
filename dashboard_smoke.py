"""Exercise the running local application in a fresh Edge profile."""
from playwright.sync_api import sync_playwright
import io
from PIL import Image,ImageDraw


def main():
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page(viewport={"width":1360,"height":840})
        errors=[]
        page.on("pageerror",lambda exc: errors.append(str(exc)))
        page.goto("http://127.0.0.1:8095")
        page.wait_for_selector(".online",state="attached",timeout=30000)
        page.screenshot(path="data/dashboard_view.png")
        def send(text):
            page.fill("#input",text)
            page.press("#input","Enter")
            page.wait_for_selector(".bot:last-child button",timeout=60000)
            print(page.locator(".bot").last.inner_text()[:120],flush=True)
        send("What is 15% of 400?")
        assert "60" in page.locator(".bot").last.inner_text()
        page.click("#new")
        send("/code sort")
        assert "sorted" in page.locator(".bot").last.inner_text()
        page.reload()
        page.wait_for_selector(".bot")
        assert page.locator("#recent div").count()==2
        page.locator("#recent div").last.locator("button").first.click()
        assert "60" in page.locator(".bot").last.inner_text()
        im=Image.new("RGB",(64,64),"white")
        ImageDraw.Draw(im).ellipse((15,15,48,48),fill=(220,45,45))
        buf=io.BytesIO()
        im.save(buf,format="PNG")
        page.set_input_files("#file",dict(name="red.png",mimeType="image/png",buffer=buf.getvalue()))
        page.click("#send")
        page.wait_for_selector(".bot:last-child button")
        print(page.locator(".bot").last.inner_text(),flush=True)
        assert "red" in page.locator(".bot").last.inner_text()
        page.click("#new")
        page.click("#neural")
        send("hello")
        assert page.locator(".bot").last.inner_text().strip()!="KAIN"
        page.click("#new")
        page.set_viewport_size({"width":390,"height":844})
        page.screenshot(path="data/dashboard_mobile.png")
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        page.click("#menu")
        page.click("#skills")
        page.click("#dismiss")
        assert not errors,errors
        print("Dashboard smoke passed",flush=True)
        browser.close()


if __name__=="__main__":
    main()
