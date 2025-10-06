import os
import sys
import json
from typing import Optional
import csv

# Ensure project root is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.logger_definition import logger
from app.subjects_update.db.database import SessionLocal, get_all_faculties
from app.subjects_update.db.models import Course


def update_categories_in_db(
    mapping_path: str,
    faculty: Optional[str] = None
) -> int:
    """
    Update Course.category according to a JSON mapping {old: new}.

    Returns the number of updated rows.
    """
    # Resolve mapping relative to this script's directory if not absolute
    if not os.path.isabs(mapping_path):
        mapping_path = os.path.join(os.path.dirname(__file__), mapping_path)
    if not os.path.isfile(mapping_path):
        raise FileNotFoundError(f"Mapping file not found: {mapping_path}")

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping: dict[str, str] = json.load(f)

    normalized_mapping = {str(k).strip(): str(v).strip() for k, v in mapping.items()}

    db = SessionLocal()
    updated = 0
    backup_rows: list[tuple] = []
    try:
        query = db.query(Course)
        if faculty:
            query = query.filter(Course.faculty == faculty)

        candidates = query.filter(Course.category.in_(list(normalized_mapping.keys()))).all()
        logger.info(
            f"Found {len(candidates)} courses to consider for category update"
            + (f" (faculty={faculty})" if faculty else "")
        )

        for course in candidates:
            original = course.category or ""
            new_value = normalized_mapping.get(original, original)
            if new_value != original:
                backup_rows.append(
                    (
                        course.id,
                        course.course_code,
                        course.faculty,
                        course.semester,
                        original,
                        new_value,
                    )
                )
                course.category = new_value
                updated += 1
        db.commit()
        logger.info(f"Committed {updated} category updates to database")
        return updated
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to update categories: {e}")
        raise
    finally:
        db.close()

def main() -> dict[str, int]:
    """
    Update categories for all faculties except 'FI' using the JSON mapping at mapping_path.
    Commits changes; no other options.
    Returns a dict {faculty: updated_count}.
    """
    faculties = [f for f in get_all_faculties() if f and f.upper() != "FI"]
    logger.info(f"Updating categories for {len(faculties)} faculties (excluding FI): {', '.join(faculties)}")

    results: dict[str, int] = {}
    for fac in faculties:
        count = update_categories_in_db(
            mapping_path="category_name_mapping_20251006-110728.json",
            faculty=fac
        )
        results[fac] = count
    total = sum(results.values())
    logger.info(f"Updated {total} rows across faculties (excluding FI)")
    return results


if __name__ == "__main__":
    main()


