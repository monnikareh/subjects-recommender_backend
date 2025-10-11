import os
import shutil
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from app.logger_definition import logger

load_dotenv()
ISCREDS_COOKIE = os.getenv("ISCREDS_COOKIE")
ISSESSION_ISCREDS_COOKIE = os.getenv("ISSESSION_ISCREDS_COOKIE")
download_dir = os.path.join(Path.home(), 'Downloads')

# --- Faculties ---
faculties = ["lf", "ff", "prf", "fss", "přf", "fi", "pdf", "esf"]

# --- HTTP session setup ---
session = requests.Session()

# Set up cookies for authentication
cookies = {
    '__Host-iscreds': ISCREDS_COOKIE,
    '__Host-issession-iscreds': ISSESSION_ISCREDS_COOKIE
}

# Headers for requests
headers = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36",
    "Referer": "https://is.muni.cz/auth/prezentator/",
    "Origin": "https://is.muni.cz",
}

def generate_subjects_info_all_faculties():
    for faculty in faculties:
        if not generate_subjects_info_faculty(faculty):
            return False
    session.close()
    return True


def generate_subjects_info_faculty(faculty):
    base_dir = os.path.dirname(__file__)
    input_file = os.path.join(base_dir, f"prezentator-inputs/prezentator-input_{faculty}.txt")

    if not os.path.isfile(input_file):
        logger.warning(f"Input file for {faculty} not found: {input_file}")
        return False

    url = 'https://is.muni.cz/auth/prezentator/'

    try:
        data = {
            "keyfile2": "",  # empty field for file URL
            "soubor": "a",   # "Výstup do souboru" (file output)
            "typ": "xml",    # "Výstup v XML" (XML output)
            "kodovani": "utf-8",  # "Kódování UTF-8" (UTF-8 encoding)
            "vlozit": "Zpracovat předlohu",  # submit button
        }

        files = {}
        with open(input_file, "rb") as f:
            file_content = f.read()
        files["keyfile"] = (f"prezentator-input_{faculty}.txt", file_content, "text/plain")

        # Send POST request
        logger.info(f"Submitting form for faculty {faculty}...")
        logger.info(f"Form data: {data}")
        logger.info(f"Cookies: {cookies}")
        response = session.post(url, headers=headers, cookies=cookies, data=data, files=files)
        
        if response.status_code != 200:
            logger.error(f"Request failed for faculty {faculty}. Status code: {response.status_code}")
            return False

        logger.info(f"Form submitted successfully for faculty {faculty}. Status code: {response.status_code}")
        logger.info(f"Response content type: {response.headers.get('content-type', 'unknown')}")
        logger.info(f"Response length: {len(response.text)} characters")
        
        # Check if we got HTML instead of XML (indicates form submission failed)
        if response.text.strip().startswith('<!DOCTYPE html>'):
            logger.error(f"Received HTML response instead of XML for faculty {faculty}. This indicates form submission failed.")
            logger.error(f"Response preview: {response.text[:500]}...")
            return False
        # Save the response content to a file
        dest_folder = os.path.join(base_dir, "prezentator_outputs", faculty)
        os.makedirs(dest_folder, exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        new_filename = f"prezentator-output-{timestamp}.xml"
        dest_path = os.path.join(dest_folder, new_filename)

        with open(dest_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        
        logger.info(f"Saved response for {faculty} to: {dest_path}")

    except Exception as e:
        logger.error(f"Error processing faculty {faculty}: {e}")
        return False
    return True