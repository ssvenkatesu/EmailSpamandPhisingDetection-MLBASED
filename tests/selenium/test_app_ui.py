from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest


# ===============================
# UTILS
# ===============================
def _pick_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_app(url, timeout=40):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url):
                return
        except:
            time.sleep(1)
    raise RuntimeError("❌ App not starting")


def _build_driver(headless=False):
    pytest.importorskip("selenium.webdriver")
    from selenium import webdriver

    options = webdriver.ChromeOptions()

    if headless:
        options.add_argument("--headless=new")

    options.add_argument("--start-maximized")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")

    print("🚀 Launching Chrome Browser...")
    return webdriver.Chrome(options=options)


# ===============================
# CORE FUNCTION
# ===============================
def run_test(subject_text: str, body_text: str):
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC

    project_root = Path(__file__).resolve().parents[2]

    port = _pick_free_port()
    url = f"http://127.0.0.1:{port}"

    env = {
        **os.environ,
        "APP_ANALYSIS_DELAY_S": "0",
        "GROQ_TIMEOUT_S": "1",
        "OLLAMA_TIMEOUT_S": "1",
    }

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.headless",
            "true",
            "--server.port",
            str(port),
        ],
        cwd=project_root,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    driver = None

    try:
        print(f"🌐 Opening app at {url}")
        _wait_for_app(url)

        driver = _build_driver(headless=False)
        driver.get(url)

        wait = WebDriverWait(driver, 40)

        # ===============================
        # WAIT FOR STREAMLIT ROOT
        # ===============================
        wait.until(
            EC.presence_of_element_located(
                (By.CSS_SELECTOR, "[data-testid='stAppViewContainer']")
            )
        )

        print("✅ UI Loaded")
        time.sleep(2)  # allow full render

        # ===============================
        # WAIT FOR INPUT FIELDS (FIXED)
        # ===============================
        print("⏳ Waiting for input fields...")

        subject = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "input"))
        )

        body = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "textarea"))
        )

        print("✅ Inputs found")

        # ===============================
        # ENTER DATA
        # ===============================
        subject.clear()
        subject.send_keys(subject_text)

        body.click()
        body.clear()
        body.send_keys(body_text)

        time.sleep(1)

        # ===============================
        # CLICK BUTTON
        # ===============================
        print("🔍 Clicking Run Analysis...")

        button = wait.until(
            EC.element_to_be_clickable(
                (By.XPATH, "//button[contains(., 'Run Analysis')]")
            )
        )

        driver.execute_script("arguments[0].click();", button)

        # ===============================
        # WAIT FOR RESULT
        # ===============================
        print("⏳ Waiting for results...")

        wait.until(
            EC.presence_of_element_located(
                (By.XPATH, "//*[contains(text(),'Analysis complete')]")
            )
        )

        print("✅ Analysis Completed")

        page = driver.page_source.lower()

        print("\n=== PAGE OUTPUT (first 1000 chars) ===")
        print(page[:1000])

        driver.save_screenshot("final_success.png")
        print("📸 Screenshot saved")

        time.sleep(3)

        return page

    except Exception as e:
        print("❌ ERROR OCCURRED:", e)
        print("🔍 PAGE DEBUG:")
        if driver:
            print(driver.page_source[:2000])
        raise

    finally:
        if driver:
            driver.quit()
            print("🧹 Browser closed")

        process.terminate()
        try:
            process.wait(timeout=5)
        except:
            process.kill()

        print("🛑 Streamlit stopped")


# ===============================
# TESTS
# ===============================

@pytest.mark.selenium
def test_spam_email():
    page = run_test(
        "Win money now",
        "You won $1000 click here urgently"
    )
    assert "spam" in page or "phishing" in page


@pytest.mark.selenium
def test_safe_email():
    page = run_test(
        "Meeting Reminder",
        "Meeting tomorrow at 10 AM"
    )
    assert "safe" in page


@pytest.mark.selenium
def test_phishing_email():
    page = run_test(
        "Verify account",
        "Click here http://fakebank.com"
    )
    assert "phishing" in page or "spam" in page


@pytest.mark.selenium
def test_empty_input():
    page = run_test("", "")

    assert any(word in page for word in [
        "ready", "check the tabs", "details"
    ]), "❌ Empty input not handled"