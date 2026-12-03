"""Optional real-model browser check. Requires a running server and your own image."""

import argparse, json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8765")
    p.add_argument("--image", required=True)
    p.add_argument("--model", default="bcdata-resnext-v1")
    p.add_argument("--browser")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    tests = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, executable_path=a.browser, args=["--no-sandbox"]
        )
        page = browser.new_page(
            bypass_csp=True, viewport={"width": 1500, "height": 1000}
        )
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("dialog", lambda d: d.accept())
        page.goto(a.url)
        page.wait_for_function(
            "document.getElementById('connection').textContent.startsWith('Connected')"
        )
        page.screenshot(path=str(out / "empty.png"), full_page=True)
        page.select_option("#model", a.model)
        page.set_input_files("#files", a.image)
        page.wait_for_function("studio.state.images.length===1")
        page.click("#infer")
        page.wait_for_function(
            "studio.state.images[0].original.length>0 && !studio.state.busy",
            timeout=180000,
        )
        n = page.evaluate("studio.state.images[0].original.length")
        assert n > 0
        tests.append("Real model inference")
        for score in ["detection", "classification", "localization"]:
            page.click("[data-score=" + score + "]")
            for k in ["5", "10", "15"]:
                page.select_option("#top", k)
                assert page.locator("#queue button").count() == min(int(k), n)
                assert page.evaluate(
                    "studio.ranked().every((c,i,a)=>{const r=studio.state.images[0];return i===0 || r.original.find(o=>o.id===a[i-1].original_id).uncertainty[studio.state.score]>=r.original.find(o=>o.id===c.original_id).uncertainty[studio.state.score]})"
                )
        tests.append("Three uncertainty queues; top5/10/15 exact counts and ranking")
        page.select_option("#top", "custom")
        page.fill("#custom", "7")
        page.locator("#custom").dispatch_event("change")
        assert page.locator("#queue button").count() == min(7, n)
        page.select_option("#top", "threshold")
        page.fill("#scoreThreshold", "1000000")
        page.locator("#scoreThreshold").dispatch_event("change")
        assert page.locator("#queue button").count() == 0
        page.select_option("#top", "15")
        tests.append("Custom count and uncertainty threshold")

        page.locator("#queue button").first.click()
        original = page.evaluate("JSON.stringify(studio.state.images[0].original)")
        old = page.evaluate(
            "studio.state.images[0].cells.find(c=>c.id===studio.state.selected).x"
        )
        page.fill("#x", "25.25")
        page.fill("#y", "30.75")
        page.click("#move")
        assert (
            page.evaluate(
                "studio.state.images[0].cells.find(c=>c.id===studio.state.selected).x"
            )
            == 25.25
        )
        page.click("#undo")
        assert (
            page.evaluate(
                "studio.state.images[0].cells.find(c=>c.id===studio.state.selected).x"
            )
            == old
        )
        page.click("#redo")
        assert (
            page.evaluate(
                "studio.state.images[0].cells.find(c=>c.id===studio.state.selected).x"
            )
            == 25.25
        )
        page.locator(".newclass summary").click()
        page.fill("#className", "review-only class")
        page.click("#newClass")
        page.select_option("#classSelect", label="review-only class")
        page.click("#accept")
        assert page.evaluate("studio.state.images[0].cells.some(c=>c.reviewed)")
        assert (
            page.evaluate("JSON.stringify(studio.state.images[0].original)") == original
        )
        tests.append(
            "Move,class edit,review,undo/redo preserve immutable original outputs"
        )
        page.locator("#queue button").first.click()
        page.click("#remove")
        assert page.evaluate("studio.state.images[0].cells.some(c=>c.deleted)")
        page.click("#undo")
        tests.append("Delete and undo")
        page.click("#add")
        page.locator("#canvas").click(position={"x": 300, "y": 250})
        assert page.evaluate(
            "studio.state.images[0].cells.some(c=>c.original_id===null)"
        )
        assert (
            page.locator("#candidate")
            .inner_text()
            .find("unavailable for manual additions")
            >= 0
        )
        tests.append("Manual addition has no model uncertainty")
        session = page.evaluate("studio.session()")
        points = page.evaluate("studio.pointsExport()")
        page.evaluate("(s)=>studio.restore(s)", session)
        imported = page.evaluate("studio.pointsExport()")
        assert imported["images"][0]["points"] == points["images"][0]["points"]
        assert imported["images"][0]["classes"] == points["images"][0]["classes"]
        assert (
            "not independently verified" in imported["images"][0]["provenance_status"]
        )
        assert page.evaluate("Object.isFrozen(studio.state.images[0].original[0])")
        badscore = json.loads(json.dumps(session))
        badscore["images"][0]["original"][0]["uncertainty"]["localization"] += 1
        assert page.evaluate(
            "(s)=>studio.restore(s).then(()=>false).catch(()=>true)", badscore
        )
        injected = json.loads(json.dumps(session))
        injected["images"][0]["cells"][0]["probabilities"] = [0.5, 0.5]
        page.evaluate("(s)=>studio.restore(s)", injected)
        assert page.evaluate(
            "!('probabilities' in studio.pointsExport().images[0].points[0])"
        )
        assert page.evaluate("studio.coco().annotations.length") == len(
            points["images"][0]["points"]
        )
        tests.append(
            "Session import/export preserves coordinates/classes/original outputs; COCO counts"
        )
        # Stable repeated ranking; malformed session must be rejected.
        assert page.evaluate(
            "JSON.stringify(studio.ranked())===JSON.stringify(studio.ranked())"
        )
        bad = json.loads(json.dumps(session))
        bad["images"][0]["cells"][0]["x"] = -1
        assert page.evaluate(
            "(s)=>studio.restore(s).then(()=>false).catch(()=>true)", bad
        )
        tests.append("Malformed session rejection")
        page.locator("#queue button").first.click()
        page.screenshot(path=str(out / "real-inference.png"), full_page=True)
        page.set_viewport_size({"width": 768, "height": 1024})
        page.wait_for_timeout(200)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+2")
        page.screenshot(path=str(out / "tablet.png"), full_page=True)
        tests.append("Responsive tablet layout")
        strict = browser.new_page(viewport={"width": 1500, "height": 1000})
        strict.on("pageerror", lambda e: errors.append(str(e)))
        strict.goto(a.url)
        expect(strict.locator("#connection")).to_contain_text("Connected")
        strict.select_option("#model", a.model)
        strict.set_input_files("#files", a.image)
        expect(strict.locator("#infer")).to_be_enabled()
        strict.click("#infer")
        expect(strict.locator("#message")).to_contain_text("Ready:", timeout=180000)
        tests.append("Real inference also works with product CSP enforced")
        strict.close()
        assert not errors, errors
        (out / "results.json").write_text(
            json.dumps(dict(tests=tests, nuclei=n, javascript_errors=errors), indent=2)
        )
        browser.close()


if __name__ == "__main__":
    main()
