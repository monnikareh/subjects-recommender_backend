import logging
import os
import shutil
import time
from pathlib import Path

from dotenv import load_dotenv
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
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

# --- Faculties ---
faculties = ["lf", "ff", "prf", "fss", "přf", "fi", "pdf", "esf"]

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

service = Service(timeout=600)  # wait up to 10 minutes
driver = webdriver.Chrome(service=service, options=options)

def generate_subjects_info_all_faculties():
    try:
        for faculty in faculties:
            generate_subjects_info_faculty(faculty)
    finally:
        driver.quit()

def generate_subjects_info_faculty(faculty):
    base_dir = os.path.dirname(__file__)
    input_file = os.path.join(base_dir, f"prezentator-inputs/prezentator-input_{faculty}.txt")

    if not os.path.isfile(input_file):
        logger.warning(f"Input file for {faculty} not found: {input_file}")
        return

    driver.get("https://is.muni.cz/auth/prezentator/")

    # --- Login if needed ---
    if "prezentator" not in driver.current_url:
        try:
            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.NAME, "credential_0"))
            )
            driver.find_element(By.NAME, "credential_0").send_keys(USERNAME)
            driver.find_element(By.NAME, "credential_1").send_keys(PASSWORD + Keys.RETURN)
            WebDriverWait(driver, 10).until(
                lambda d: "prezentator" in d.current_url or "auth" not in d.current_url
            )
        except Exception:
            logger.error(f"Login failed for faculty {faculty}. Current URL: {driver.current_url}")
            return

    # --- Upload input file ---
    upload_input = WebDriverWait(driver, 10).until(
        EC.presence_of_element_located((By.NAME, "keyfile"))
    )
    upload_input.send_keys(input_file)

    # --- Select options ---
    options_mapping = {
        "soubor": ("input[name='soubor'][value='a']", "Výstup do souboru"),
        "typ": ("input[name='typ'][value='xml']", "Výstup v XML"),
        "kodovani": ("input[name='kodovani'][value='utf-8']", "Kódování UTF-8")
    }

    for name, (selector, desc) in options_mapping.items():
        radio = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, selector))
        )
        if not radio.is_selected():
            try:
                radio.click()
            except Exception:
                driver.execute_script("arguments[0].click();", radio)
        logger.info(f"Selected: {desc}")

    # --- Submit form ---
    driver.find_element(By.NAME, "vlozit").click()
    logger.info(f"Form submitted for faculty {faculty}. Waiting for download...")

    # --- Wait for download ---
    timeout = 600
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
            logger.info(f"File downloaded for {faculty}: {downloaded_file}")
            break

        elapsed += poll_interval

    if not downloaded_file:
        logger.error(f"Timeout: XML file not downloaded for {faculty}")
        return

    # --- Move to faculty-specific folder ---
    dest_folder = os.path.join(base_dir, "prezentator_outputs", faculty)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    new_filename = f"prezentator-output-{timestamp}.xml"
    dest_path = os.path.join(dest_folder, new_filename)

    shutil.move(os.path.join(download_dir, downloaded_file), dest_path)
    logger.info(f"Moved downloaded file for {faculty} to: {dest_path}")

generate_subjects_info_faculty('ff')
