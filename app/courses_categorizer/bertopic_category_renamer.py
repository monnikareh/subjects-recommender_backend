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
                    candidate = text[start : i + 1]
                    return candidate
    return None


def _chunk_list(items: List[str], chunk_size: int) -> List[List[str]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def generate_meaningful_category_names(
    raw_categories: List[str],
    context_note: Optional[str] = None,
    batch_size: int = 100,
) -> Dict[str, str]:
    """
    Ask the LLM to propose concise, human-friendly names for given category labels.

    Returns a mapping {original: improved}.
    """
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
    for batch in _chunk_list(raw_categories, max(1, batch_size)):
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
                {
                    "role": "system",
                    "content": "You are an expert academic program curator. Always reply with valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=2000,
            response_format={"type": "json_object"},
        )

        content = completion.choices[0].message.content.strip()
        logger.info(f"LLM batch response length: {len(content)} characters for {len(batch)} categories")

        json_text = content
        if not (json_text.startswith("{") and json_text.endswith("}")):
            extracted = _extract_json_object(content)
            if extracted:
                json_text = extracted

        try:
            mapping = json.loads(json_text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM JSON for batch: {e}. Falling back to identity for this batch.")
            mapping = {c: c for c in batch}

        # Basic validation for the batch
        for c in batch:
            val = mapping.get(c, c)
            if not isinstance(val, str) or not val.strip():
                val = c
            full_mapping[c] = val.strip()

    return full_mapping


def load_all_categories(faculty: Optional[str] = None) -> List[str]:
    """
    Reuse the helper that aggregates unique categories from the courses table.
    """
    categories = get_available_categories(faculty=faculty)
    # Ensure deterministic order for reproducibility
    categories = sorted(set(categories))
    logger.info(f"Loaded {len(categories)} unique categories from database.")
    return categories


def save_mapping(mapping: Dict[str, str], out_path: Optional[str] = None) -> str:
    """
    Save the mapping to JSON. If out_path is not provided, create a timestamped file
    under app/t-shape_generator/.
    """
    if not out_path:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = os.path.dirname(__file__)
        out_path = os.path.join(out_dir, f"category_name_mapping_{timestamp}.json")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved category name mapping to {out_path}")
    return out_path


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate human-friendly category names using an LLM."
    )
    parser.add_argument(
        "--faculty",
        type=str,
        default=None,
        help="Optional faculty code to filter courses (e.g., FI, FF, ESF).",
    )
    parser.add_argument(
        "--context",
        type=str,
        default=None,
        help="Optional context note to guide naming (e.g., program/faculty specifics).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output JSON path for the mapping.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of categories per LLM request (recommend 50-200).",
    )

    args = parser.parse_args()

    # Ensure token exists
    if not os.getenv("E_INFRA_API_TOKEN"):
        logger.error(
            "E_INFRA_API_TOKEN environment variable is not set. Cannot contact LLM service."
        )
        sys.exit(1)

    raw_categories = load_all_categories(faculty=args.faculty)
    if not raw_categories:
        logger.error("No categories found in database.")
        sys.exit(2)

    mapping = generate_meaningful_category_names(
        raw_categories, context_note=args.context, batch_size=max(1, args.batch_size)
    )

    # Emit a compact preview to stdout
    preview = {k: mapping[k] for k in list(mapping.keys())[:10]}
    logger.info(f"Preview of mapping (first 10): {json.dumps(preview, ensure_ascii=False)}")

    out_path = save_mapping(mapping, out_path=args.out)
    print(out_path)


if __name__ == "__main__":
    main()


