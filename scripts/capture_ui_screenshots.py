r"""Automated Retina Screenshot Capture for the Live Vietnamese ABSA Streamlit Demo.

Launches `app/streamlit_app.py` temporarily on port 8515 (light theme), drives all
4 interactive tabs via Playwright + system Chrome/Edge at 1440px width with
`device_scale_factor=2` (retina resolution), captures clean slide-ready PNGs under
`outputs/screenshots/`, and shuts the server down cleanly.

Usage (Windows PowerShell):
    $env:PYTHONIOENCODING='utf-8'
    .\.venv\Scripts\python.exe scripts\capture_ui_screenshots.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

from PIL import Image
from playwright.sync_api import Browser, Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
OUT_DIR = PROJECT_ROOT / "outputs" / "screenshots"
PORT = 8515
BASE_URL = f"http://127.0.0.1:{PORT}"


def _wait_for_streamlit(url: str, timeout_s: float = 60.0) -> None:
    """Poll Streamlit health endpoint until HTTP 200 OK."""
    health_url = f"{url}/_stcore/health"
    deadline = time.time() + timeout_s
    last_err: Optional[Exception] = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"Streamlit failed to start on {url} within {timeout_s}s: {last_err}")


def _launch_system_browser(playwright_obj) -> Browser:
    """Launch headless Chromium via installed Windows Chrome or Edge (zero browser downloads)."""
    launch_attempts = [
        {"channel": "chrome"},
        {"channel": "msedge"},
        {"executable_path": r"C:\Program Files\Google\Chrome\Application\chrome.exe"},
        {"executable_path": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"},
        {"executable_path": r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"},
    ]
    errors = []
    for kwargs in launch_attempts:
        exe = kwargs.get("executable_path")
        if exe and not Path(exe).exists():
            continue
        try:
            return playwright_obj.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--font-render-hinting=none",
                ],
                **kwargs,
            )
        except Exception as exc:
            errors.append(f"{kwargs}: {exc}")
    raise RuntimeError(f"Could not launch Chrome/Edge via Playwright: {errors}")


def _wait_for_streamlit_idle(page: Page, timeout_ms: int = 90000) -> None:
    """Wait until Streamlit finishes running scripts, spinners disappear, and fonts load."""
    # Wait for initial app container
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=timeout_ms)
    # Wait until the top-right running indicator & spinners are absent
    page.wait_for_function(
        """() => {
            const status = document.querySelector('[data-testid="stStatusWidget"]');
            const spinners = document.querySelectorAll('[data-testid="stSpinner"]');
            const skeletons = document.querySelectorAll('[data-testid="stSkeleton"]');
            const statusBusy = status && status.innerText && status.innerText.trim().length > 0;
            return !statusBusy && spinners.length === 0 && skeletons.length === 0;
        }""",
        timeout=timeout_ms,
    )
    # Ensure Google Fonts (Be Vietnam Pro / JetBrains Mono) have finished loading
    try:
        page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    except Exception:
        pass
    time.sleep(0.9)


def _collapse_sidebar_and_polish(page: Page) -> None:
    """Collapse sidebar cleanly and hide Streamlit chrome bar for crisp presentation framing."""
    # Collapse sidebar if currently expanded
    try:
        collapse_btn = page.locator(
            '[data-testid="stSidebarCollapseButton"] button, '
            'section[data-testid="stSidebar"] button[aria-label*="Close"], '
            'section[data-testid="stSidebar"] button[aria-label*="Collapse"]'
        ).first
        if collapse_btn.is_visible(timeout=2000):
            collapse_btn.click()
            time.sleep(0.6)
    except Exception:
        pass

    # Inject clean framing CSS directly in browser (non-destructive, presentation capture only)
    page.add_style_tag(
        content="""
        header[data-testid="stHeader"] { display: none !important; }
        [data-testid="stDecoration"] { display: none !important; }
        [data-testid="stToolbar"] { display: none !important; }
        section[data-testid="stSidebar"] { display: none !important; }
        [data-testid="collapsedControl"] { display: none !important; }
        .block-container {
            padding-top: 0.75rem !important;
            padding-bottom: 1.5rem !important;
            max-width: 1400px !important;
        }
        .attn-token {
            padding: 0.14rem 0.34rem !important;
            font-size: 0.84rem !important;
        }
        .attn-box {
            padding: 0.72rem 0.9rem !important;
            margin-bottom: 0.65rem !important;
        }
        ::-webkit-scrollbar { display: none !important; }
        """
    )
    time.sleep(0.4)


def _scroll_app_to(page: Page, y_px: int) -> None:
    """Scroll Streamlit's actual scroll container (stMain or window) cleanly."""
    page.evaluate(
        """(y) => {
            const candidates = [
                document.querySelector('[data-testid="stMain"]'),
                document.querySelector('section.main'),
                document.querySelector('[data-testid="stAppViewContainer"]'),
                document.scrollingElement,
            ].filter(Boolean);
            for (const el of candidates) {
                el.scrollTop = y;
            }
            window.scrollTo(0, y);
        }""",
        int(max(0, y_px)),
    )
    time.sleep(0.45)


def _scroll_element_to_top(page: Page, js_finder: str, offset_px: int = 14) -> bool:
    """Scroll the element returned by `js_finder` cleanly near the top of the viewport."""
    found = page.evaluate(
        f"""(offset) => {{
            const el = ({js_finder})();
            if (!el) return false;
            const scroller =
                document.querySelector('[data-testid="stMain"]') ||
                document.querySelector('section.main') ||
                document.scrollingElement;
            const rect = el.getBoundingClientRect();
            const cur = scroller ? scroller.scrollTop : window.scrollY;
            const target = Math.max(0, cur + rect.top - offset);
            if (scroller) scroller.scrollTop = target;
            window.scrollTo(0, target);
            return true;
        }}""",
        int(offset_px),
    )
    time.sleep(0.5)
    return bool(found)


def _click_tab(page: Page, tab_index: int) -> None:
    """Click Streamlit tab by 0-based index and wait for idle + Plotly SVG paint."""
    tabs = page.get_by_role("tab")
    tabs.nth(tab_index).scroll_into_view_if_needed()
    tabs.nth(tab_index).click()
    _wait_for_streamlit_idle(page)
    # Extra settle time for Plotly SVG & dataframes to finish layout
    time.sleep(1.2)


def _wait_for_visible_plotly(page: Page, timeout_ms: int = 30000) -> None:
    """Wait until at least one visible Plotly SVG chart has rendered in the active tab."""
    page.wait_for_function(
        """() => {
            const svgs = Array.from(document.querySelectorAll('.js-plotly-plot .main-svg'));
            return svgs.some(svg => {
                const r = svg.getBoundingClientRect();
                return r.width > 200 && r.height > 150;
            });
        }""",
        timeout=timeout_ms,
    )
    time.sleep(1.0)


def _assert_no_errors_on_page(page: Page, label: str) -> None:
    """Verify zero Streamlit exceptions or error boxes are rendered."""
    n_exc = page.locator('[data-testid="stException"]').count()
    if n_exc > 0:
        msg = page.locator('[data-testid="stException"]').first.inner_text()
        raise RuntimeError(f"Streamlit exception rendered on {label}: {msg}")


def capture_all_screenshots() -> Dict[str, Tuple[int, int, int]]:
    """Run live Streamlit capture and return `{filename: (width, height, bytes)}`."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.headless",
        "true",
        "--server.port",
        str(PORT),
        "--theme.base",
        "light",
        "--browser.gatherUsageStats",
        "false",
        "--client.toolbarMode",
        "minimal",
    ]

    log_path = OUT_DIR / "_streamlit_capture.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    results: Dict[str, Tuple[int, int, int]] = {}
    try:
        print(f"Starting Streamlit on {BASE_URL} ...")
        _wait_for_streamlit(BASE_URL, timeout_s=60.0)
        print("Streamlit HTTP 200 OK. Launching headless browser (1440x900 @ 2x retina)...")

        with sync_playwright() as pw:
            browser = _launch_system_browser(pw)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=2,
                locale="vi-VN",
            )
            page = context.new_page()
            page.goto(BASE_URL, wait_until="networkidle", timeout=90000)

            # Wait for initial 3-tier inference on default contrasting preset to complete
            _wait_for_streamlit_idle(page, timeout_ms=120000)
            page.wait_for_selector(".aspect-pred-row", timeout=120000)
            _collapse_sidebar_and_polish(page)

            # ------------------------------------------------------------------
            # TAB 1: Contrasting Clause Live 3-Tier Comparison
            # ------------------------------------------------------------------
            print("Capturing Tab 1: Live 3-Tier Comparison...")
            # Trigger one warm re-run via primary button so latencies reflect true steady-state ms
            run_btn = page.get_by_role("button", name="🚀 Phân tích 3 Tầng NLP")
            if run_btn.count() > 0:
                run_btn.first.click()
                _wait_for_streamlit_idle(page, timeout_ms=120000)
                page.wait_for_selector(".aspect-pred-row", timeout=120000)
            _assert_no_errors_on_page(page, "Tab 1")

            # Clean 1440x865 framing showing Pipeline Inspector + all 3 Tier Cards with zero cut-off
            page.set_viewport_size({"width": 1440, "height": 865})
            time.sleep(0.35)
            _scroll_element_to_top(
                page,
                """() => {
                    const cards = Array.from(document.querySelectorAll('.absa-card'));
                    return cards.find(c => c.innerText.includes('Bộ kiểm tra tiền xử lý')) || cards[0];
                }""",
                offset_px=16,
            )
            tab1_path = OUT_DIR / "ui_tab1_comparison.png"
            page.screenshot(path=str(tab1_path), full_page=False)

            # ------------------------------------------------------------------
            # TAB 2: Attention Heatmaps (BiLSTM vs PhoBERT)
            # ------------------------------------------------------------------
            print("Capturing Tab 2: Attention Interpretability Heatmaps...")
            page.set_viewport_size({"width": 1440, "height": 900})
            _scroll_app_to(page, 0)
            _click_tab(page, 1)
            page.wait_for_selector(".attn-box", timeout=30000)
            _assert_no_errors_on_page(page, "Tab 2")

            # Frame all 3 detected aspect heatmaps (BATTERY, CAMERA, SCREEN) cleanly with zero bottom clip
            page.set_viewport_size({"width": 1440, "height": 775})
            time.sleep(0.35)
            _scroll_element_to_top(
                page,
                """() => document.querySelector('.attn-box')""",
                offset_px=18,
            )
            tab2_path = OUT_DIR / "ui_tab2_attention.png"
            page.screenshot(path=str(tab2_path), full_page=False)

            # ------------------------------------------------------------------
            # TAB 3: Benchmark Dashboard & Ablation Study
            # ------------------------------------------------------------------
            print("Capturing Tab 3: Benchmark Dashboard & Plotly Charts...")
            page.set_viewport_size({"width": 1440, "height": 900})
            _scroll_app_to(page, 0)
            _click_tab(page, 2)
            _wait_for_visible_plotly(page, timeout_ms=30000)
            _assert_no_errors_on_page(page, "Tab 3")

            # Frame Best-Model KPI cards + Overall Benchmark Bar Chart + full 7-row Leaderboard Table
            page.set_viewport_size({"width": 1440, "height": 885})
            time.sleep(0.4)
            _scroll_element_to_top(
                page,
                """() => {
                    const grids = Array.from(document.querySelectorAll('.kpi-grid'));
                    return grids.find(g => g.innerText && g.innerText.includes('MÔ HÌNH TỐT NHẤT')) ||
                           grids.find(g => g.innerText && g.innerText.toLowerCase().includes('mô hình tốt nhất')) ||
                           grids[1] || grids[0];
                }""",
                offset_px=16,
            )
            tab3_path = OUT_DIR / "ui_tab3_benchmark.png"
            page.screenshot(path=str(tab3_path), full_page=False)

            # ------------------------------------------------------------------
            # TAB 4: Linguistic Error Analysis Explorer
            # ------------------------------------------------------------------
            print("Capturing Tab 4: Linguistic Error Analysis Explorer...")
            page.set_viewport_size({"width": 1440, "height": 900})
            _scroll_app_to(page, 0)
            _click_tab(page, 3)
            _wait_for_visible_plotly(page, timeout_ms=30000)
            _assert_no_errors_on_page(page, "Tab 4")

            # Frame Linguistic Error Explorer filter + complete Test Sample #910 card with zero bottom clip
            page.set_viewport_size({"width": 1440, "height": 775})
            time.sleep(0.4)
            _scroll_element_to_top(
                page,
                """() => {
                    const hs = Array.from(document.querySelectorAll('h5, h4'));
                    return hs.find(e => e.innerText && e.innerText.includes('Trình duyệt mẫu lỗi thực tế')) || hs[0];
                }""",
                offset_px=16,
            )
            tab4_path = OUT_DIR / "ui_tab4_errors.png"
            page.screenshot(path=str(tab4_path), full_page=False)

            context.close()
            browser.close()

        for path in (tab1_path, tab2_path, tab3_path, tab4_path):
            with Image.open(path) as img:
                w, h = img.size
            size_b = path.stat().st_size
            results[path.name] = (w, h, size_b)
            print(f"  SAVED {path.name}: {w}x{h} px ({size_b / 1024:.1f} KB)")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_file.close()
        if log_path.exists():
            try:
                log_path.unlink()
            except Exception:
                pass
        print("Temporary Streamlit server shut down cleanly.")

    return results


if __name__ == "__main__":
    capture_all_screenshots()
