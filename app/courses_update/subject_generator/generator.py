import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv

from app.logger_definition import logger

load_dotenv()
ISCREDS_COOKIE = os.getenv("ISCREDS_COOKIE")
ISSESSION_ISCREDS_COOKIE = os.getenv("ISSESSION_ISCREDS_COOKIE")
download_dir = os.path.join(Path.home(), 'Downloads')

session = requests.Session()

cookies = {
    '__Host-iscreds': ISCREDS_COOKIE,
    '__Host-issession-iscreds': ISSESSION_ISCREDS_COOKIE
}

headers = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36",
    "Referer": "https://is.muni.cz/auth/prezentator/",
    "Origin": "https://is.muni.cz",
}

FACULTIES = ["lf", "ff", "prf", "fss", "přf", "fi", "pdf", "esf"]

def generate_subjects_info_faculty(faculty):
    base_dir = os.path.dirname(__file__)
    input_file = os.path.join(base_dir, f"prezentator-inputs/prezentator-input_{faculty}.txt")

    if not os.path.isfile(input_file):
        logger.warning(f"Input file for {faculty} not found: {input_file}")
        return False

    url = 'https://is.muni.cz/auth/prezentator/'

    try:
        data = {
            "keyfile2": "",
            "soubor": "a",
            "typ": "xml",
            "kodovani": "utf-8",
            "vlozit": "Zpracovat předlohu",
        }
        with open(input_file, "rb") as f:
            file_content = f.read()
        files = {"keyfile": (f"prezentator-input_{faculty}.txt", file_content, "text/plain")}

        # creates a session local to this thread — does not reuse a global Session across threads
        with requests.Session() as session:
            logger.info(f"Submitting form for faculty {faculty}...")
            response = session.post(url, headers=headers, cookies=cookies, data=data, files=files)

            if response.status_code != 200:
                logger.error(f"Request failed for faculty {faculty}. Status code: {response.status_code}")
                return False

            if response.text.strip().startswith('<!DOCTYPE html>'):
                logger.error(
                    f"Received HTML response instead of XML for faculty {faculty}. This indicates form submission failed.")
                logger.error(f"Response preview: {response.text[:500]}...")
                return False

            dest_folder = os.path.join(base_dir, "prezentator_outputs", faculty)
            os.makedirs(dest_folder, exist_ok=True)
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            new_filename = f"prezentator-output-{timestamp}.xml"
            dest_path = os.path.join(dest_folder, new_filename)
            with open(dest_path, 'w', encoding='utf-8') as out:
                out.write(response.text)

            logger.info(f"Saved response for {faculty} to: {dest_path}")
            return faculty, True, dest_path

    except Exception as e:
        logger.exception(f"Error processing faculty {faculty}: {e}")
        return faculty, False, str(e)


def generate_subjects_info_all_faculties():
    results = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(generate_subjects_info_faculty, f): f for f in FACULTIES}
        for fut in as_completed(futures):
            faculty = futures[fut]
            try:
                f, ok, info = fut.result()
                results[f] = (ok, info)
            except Exception as e:
                logger.exception(f"Worker exception for {faculty}: {e}")
                results[faculty] = (False, str(e))
    return results