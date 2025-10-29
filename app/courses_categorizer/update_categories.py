import os
import sys
import json
from pathlib import Path
from typing import Optional, List

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.logger_definition import logger
from app.db.database import SessionLocal, get_all_faculties
from app.db.models import Course


def update_categories_in_db(
    mapping_path: Path,
    faculty: Optional[str] = None
) -> int:
    """
    Update Course.category according to a JSON mapping {old: new}.
    Returns the number of updated rows.
    """
    if not os.path.isabs(mapping_path):
        mapping_path = os.path.join(os.path.dirname(__file__), mapping_path)
    if not os.path.isfile(mapping_path):
        raise FileNotFoundError(f"Mapping file not found: {mapping_path}")

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping: dict[str, str] = json.load(f)

    normalized_mapping = {str(k).strip(): str(v).strip() for k, v in mapping.items()}

    db = SessionLocal()
    updated = 0
    backup_rows: List[tuple] = []
    try:
        query = db.query(Course)
        if faculty:
            query = query.filter(Course.faculty == faculty)

        candidates = query.filter(Course.category.in_(list(normalized_mapping.keys()))).all()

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
        return updated
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to update categories: {e}")
        raise
    finally:
        db.close()

def main() -> dict[str, int]:
    # faculties = [f for f in get_all_faculties() if f and f.upper() != "FI"]
    # faculties = ["FI"]
    # faculties = get_all_faculties()
    # faculties = []
    results: dict[str, int] = {}
    files = list(Path("outputs").glob(f"category_name_mapping_*.json"))
    newest_output = max(files, key=lambda f: f.stat().st_mtime)
    print(newest_output)
    for fac in faculties:
        count = update_categories_in_db(
            mapping_path=newest_output,
            faculty=fac
        )
        logger.info(f"Updated {count} categories for faculty {fac}")
        results[fac] = count
    return results

if __name__ == "__main__":
    main()


