from app.db.database import test_connection, save_not_existing_courses
from app.logger_definition import logger
from app.subjects_update.data_processor import parse_courses, parse_courses_for_faculty
from app.subjects_update.subject_generator.generator import generate_subjects_info_faculty, \
    generate_subjects_info_all_faculties


def update_subjects(faculty=None):
    """
    Update subjects in the database.
    
    Args:
        faculty: If specified, only parse courses for this faculty. If None, parse all faculties.
    """
    logger.info("=== Starting subject update job ===")
    try:
        if faculty:
            if not generate_subjects_info_faculty(faculty):
                logger.error("Something went wrong while generating the subjects info.")
                return
        else:
            if not generate_subjects_info_all_faculties():
                logger.error("Something went wrong while generating the subjects info.")
                return

        if not test_connection():
            logger.error("DB connection failed")
            return

        #if not create_tables():
        #    logger.error("Table creation failed")
        #    return

        if faculty:
            logger.info(f"Parsing courses for faculty: {faculty}")
            courses = parse_courses_for_faculty(faculty)
        else:
            logger.info("Parsing courses for all faculties")
            courses = parse_courses()
            
        if courses:
            logger.info(f"Parsed {len(courses)} courses, saving to DB...")
            # save_courses_to_database(courses)
            save_not_existing_courses(courses)
        else:
            logger.warning("No courses parsed")
    except Exception as e:
        logger.exception(f"Subject updater crashed: {e}")
    finally:
        logger.info("=== Subject update job finished ===")
