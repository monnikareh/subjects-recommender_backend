#!/usr/bin/env python3
import os
import sys
import json
from datetime import datetime
from typing import Dict, List, Optional
import re

# Ensure project root is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.logger_definition import logger
from app.recommender.simple_recommender import (
    get_openai_client,
    get_recommended_model,
    get_available_categories,
)


def _extract_json_object(text: str) -> Optional[str]:
    """
    Try to extract a top-level JSON object from arbitrary text by matching braces.
    Returns the JSON string if found; otherwise None.
    """
    # Quick path: already looks like a JSON object
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    # Try to find the first balanced {...}
    start_indices = [m.start() for m in re.finditer(r"\{", text)]
    for start in start_indices:
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def _chunk_list(items: List[str], chunk_size: int) -> List[List[str]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def generate_meaningful_category_names(
    raw_categories: List[str],
    context_note: Optional[str] = None,
    batch_size: int = 100,
) -> Dict[str, str]:
    if not raw_categories:
        logger.warning("No categories provided to rename.")
        return {}

    guidance = (
        "The names should be short (≤ 4 words), specific, and unambiguous. "
        "Prefer common academic/industry phrasing, avoid jargon and abbreviations unless standard (e.g. NLP). "
        "Do not invent new topics not present in the original label."
    )
    if context_note:
        guidance += f" Context: {context_note.strip()}"

    client = get_openai_client()
    model = get_recommended_model()
    full_mapping: Dict[str, str] = {}

    for batch in _chunk_list(raw_categories, batch_size):
        categories_text = "\n".join(f"- {c}" for c in batch)
        prompt = f"""You are helping to improve names of topic clusters (from BERTopic) used to categorize university courses.

Original category labels:
{categories_text}

Task:
1) For each original label, propose a clearer, more human-friendly name.
2) Keep the original meaning; do not broaden or narrow significantly.
3) Prefer canonical terminology used in course catalogs.
4) Output a single JSON object mapping original → improved names (all keys must be present).

Constraints:
- {guidance}
- Respond with valid JSON only, no extra commentary.
"""

        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert academic program curator. Always reply with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=2000,
            response_format={"type": "json_object"},
        )

        content = completion.choices[0].message.content.strip()
        json_text = content
        if not (json_text.startswith("{") and json_text.endswith("}")):
            extracted = _extract_json_object(content)
            if extracted:
                json_text = extracted

        try:
            mapping = json.loads(json_text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM JSON for batch: {e}. Falling back to identity mapping for this batch.")
            mapping = {c: c for c in batch}

        for c in batch:
            val = mapping.get(c, c)
            if not isinstance(val, str) or not val.strip():
                val = c
            full_mapping[c] = val.strip()

    return full_mapping


def load_all_categories(faculty: Optional[str] = None) -> List[str]:
    """
    Load all categories and keep only those that start with a number.
    """
    categories = get_available_categories(faculty=faculty)
    # Keep only those starting with a digit (e.g. "1. Something", "02 - Topic")
    numeric_categories = [c for c in categories if c and c[0].isdigit()]
    numeric_categories = sorted(set(numeric_categories))
    logger.info(
        f"Loaded {len(categories)} total categories, {len(numeric_categories)} starting with a number (faculty={faculty})."
    )
    return numeric_categories


def save_mapping(mapping: Dict[str, str], out_path: Optional[str] = None) -> str:
    if not out_path:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = os.path.dirname(__file__)
        out_path = os.path.join(out_dir, f"category_name_mapping_{timestamp}.json")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved category name mapping to {out_path}")
    return out_path


def run_for_faculties(
    faculties: Optional[List[Optional[str]]] = None,
    context: Optional[str] = None,
    out_dir: Optional[str] = None,
    batch_size: int = 100,
) -> None:
    """
    Direct-call version of main().
    Example:
        run_for_faculties(["FI", "FF"], context="Faculty-specific terminology", out_dir="outputs/")
    """
    if not os.getenv("E_INFRA_API_TOKEN"):
        raise RuntimeError("E_INFRA_API_TOKEN environment variable is not set. Cannot contact LLM service.")

    faculties = faculties or [None]  # if empty, run once for all
    for faculty in faculties:
        logger.info(f"=== Processing faculty: {faculty or 'ALL'} ===")
        raw_categories = load_all_categories(faculty=faculty)
        if not raw_categories:
            logger.warning(f"No numeric-starting categories found for faculty={faculty}. Skipping.")
            continue

        mapping = generate_meaningful_category_names(
            raw_categories, context_note=context, batch_size=batch_size
        )

        preview = dict(list(mapping.items())[:10])
        logger.info(f"Preview of mapping (first 10) for faculty={faculty}: {json.dumps(preview, ensure_ascii=False)}")

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            faculty_tag = faculty if faculty else "ALL"
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            out_path = os.path.join(out_dir, f"category_name_mapping_{faculty_tag}_{timestamp}.json")
        else:
            out_path = None

        save_mapping(mapping, out_path=out_path)


# Example usage if you run this directly (no CLI):
if __name__ == "__main__":
    run_for_faculties(
        faculties=["FI"],  # [] for all faculties
        context="Faculty-specific academic topics",
        out_dir="./outputs",
        batch_size=100,
    )
