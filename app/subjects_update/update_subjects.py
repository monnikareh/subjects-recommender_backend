from app.subjects_update.db.data_processor import parse_courses
from app.logger_definition import logger
from app.subjects_update.db.database import create_tables, test_connection, save_courses_to_database
from app.subjects_update.subject_generator.generator import generate_subjects_info_all_faculties


def update_subjects():
    logger.info("=== Starting subject update job ===")
    try:
        generate_subjects_info_all_faculties()

        if not test_connection():
            logger.error("DB connection failed")
            return

        if not create_tables():
            logger.error("Table creation failed")
            return

        courses = parse_courses()
        if courses:
            logger.info(f"Parsed {len(courses)} courses, saving to DB...")
            save_courses_to_database(courses)
        else:
            logger.warning("No courses parsed")
    except Exception as e:
        logger.exception(f"Subject updater crashed: {e}")
    finally:
        logger.info("=== Subject update job finished ===")