from typing import Optional, Callable
from app.logger_definition import logger
from app.db.database import test_connection, save_not_existing_courses
from app.courses_update.data_processor import parse_courses, parse_courses_for_faculty
from app.courses_update.subject_generator.generator import (
    generate_subjects_info_faculty,
    generate_subjects_info_all_faculties
)

def update_subjects(
    faculty: Optional[str] = None,
    check_cancel: Optional[Callable[[], bool]] = None,
):
    """
    Update subjects in the database.
    Optional callbacks:
      - check_cancel(): returns True when the caller requests cancellation.
      - progress_callback(progress: float): receives 0..100 progress updates.
    """
    logger.info("=== Starting subject update job ===")
    try:
        if check_cancel and check_cancel():
            raise Exception("Cancelled by user")

        if faculty:
            if not generate_subjects_info_faculty(faculty):
                logger.error("Something went wrong while generating the subjects info.")
                return
        else:
            if not generate_subjects_info_all_faculties():
                logger.error("Something went wrong while generating the subjects info.")
                return

        if check_cancel and check_cancel():
            raise Exception("Cancelled by user")

        if not test_connection():
            logger.error("DB connection failed")
            return

        if check_cancel and check_cancel():
            raise Exception("Cancelled by user")

        if faculty:
            logger.info(f"Parsing courses for faculty: {faculty}")
            courses = parse_courses_for_faculty(faculty)
        else:
            logger.info("Parsing courses for all faculties")
            courses = parse_courses()

        if check_cancel and check_cancel():
            raise Exception("Cancelled by user")

        if courses:
            logger.info(f"Parsed {len(courses)} courses, saving to DB...")
            save_not_existing_courses(courses)
        else:
            logger.warning("No courses parsed")
    except Exception as e:
        logger.exception(f"Subject updater crashed: {e}")
        raise
    finally:
        logger.info("=== Subject update job finished ===")
