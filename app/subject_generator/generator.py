import logging
import os
import shutil
import time
from pathlib import Path

from dotenv import load_dotenv
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.wait import WebDriverWait

# --- Setup logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# --- Load credentials ---
load_dotenv()
USERNAME = os.getenv("IS_MUNI_USERNAME")
PASSWORD = os.getenv("IS_MUNI_PASSWORD")
download_dir = os.path.join(Path.home(), 'Downloads')

# --- Chrome setup ---
options = Options()
options.add_argument("--headless")
options.add_argument("--disable-gpu")
options.add_argument("--no-sandbox")
options.add_experimental_option("prefs", {
    "download.default_directory": download_dir,
    "download.prompt_for_download": False,
    "download.directory_upgrade": True,
    "safebrowsing.enabled": True,
})

driver = webdriver.Chrome(options=options)

try:
    driver.get("https://is.muni.cz/auth/prezentator/")

    WebDriverWait(driver, 10).until(
        EC.presence_of_element_located((By.NAME, "credential_0"))
    )

    user_input = driver.find_element(By.NAME, "credential_0")
    pass_input = driver.find_element(By.NAME, "credential_1")

    user_input.send_keys(USERNAME)
    pass_input.send_keys(PASSWORD)
    pass_input.send_keys(Keys.RETURN)

    WebDriverWait(driver, 10).until(
        lambda d: "prezentator" in d.current_url or "auth" not in d.current_url
    )

    base_dir = os.path.dirname(__file__)
    if "prezentator" in driver.current_url:
        xml_file_path = os.path.join(base_dir, "prezentator-input.txt")
        assert os.path.isfile(xml_file_path), "❌ XML file not found."

        upload_input = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.NAME, "keyfile"))
        )
        upload_input.send_keys(xml_file_path)

        # --- Select "Výstup do souboru" ---
        soubor_radio = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "input[name='soubor'][value='a']"))
        )
        if not soubor_radio.is_selected():
            try:
                soubor_radio.click()
            except Exception:
                driver.execute_script("arguments[0].click();", soubor_radio)
        logger.info("Selected: Výstup do souboru")

        # --- Select "Výstup v XML" ---
        xml_radio = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "input[name='typ'][value='xml']"))
        )
        if not xml_radio.is_selected():
            try:
                xml_radio.click()
            except Exception:
                driver.execute_script("arguments[0].click();", xml_radio)
        logger.info("Selected: Výstup v XML")

        # --- Select "Kódování UTF-8" ---
        encoding_radio = driver.find_element(By.CSS_SELECTOR, "input[name='kodovani'][value='utf-8']")
        if not encoding_radio.is_selected():
            try:
                encoding_radio.click()
            except Exception:
                driver.execute_script("arguments[0].click();", encoding_radio)
        logger.info("Selected: Kódování UTF-8")

        # Submit the form
        driver.find_element(By.NAME, "vlozit").click()
        logger.info("Form submitted. Waiting for file download...")

        # Wait for download
        timeout = 30
        poll_interval = 1
        elapsed = 0

        before_files = set(os.listdir(download_dir))
        downloaded_file = None

        while elapsed < timeout:
            time.sleep(poll_interval)
            after_files = set(os.listdir(download_dir))
            new_files = after_files - before_files

            new_files = {f for f in new_files if not f.endswith(".crdownload")}
            xml_files = [f for f in new_files if f.lower().endswith(".xml")]

            if xml_files:
                downloaded_file = xml_files[0]
                logger.info(f"File downloaded: {downloaded_file}")
                break

            elapsed += poll_interval

        if not downloaded_file:
            raise TimeoutError(f"Timeout: XML file not downloaded in {timeout} seconds.")

        src_path = os.path.join(download_dir, downloaded_file)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        new_filename = f"prezentator-output-{timestamp}.xml"
        dest_path = os.path.join(os.path.join(base_dir, "prezentator_outputs"), new_filename)

        shutil.move(src_path, dest_path)
        logger.info(f"Moved downloaded file to: {dest_path}")

    else:
        logger.error("Login may have failed. Current URL: %s", driver.current_url)

finally:
    driver.quit()
