from app.subjects_update.db.data_processor import parse_courses, parse_courses_for_faculty
from app.logger_definition import logger
from app.subjects_update.db.database import create_tables, test_connection, save_courses_if_not_exists, \
    save_courses_to_database
from app.subjects_update.subject_generator.generator import generate_subjects_info_all_faculties, \
    generate_subjects_info_faculty

def update_subjects(faculty=None):
    """
    Update subjects in the database.
    
    Args:
        faculty: If specified, only parse courses for this faculty. If None, parse all faculties.
    """
    logger.info("=== Starting subject update job ===")
    try:
      #  if not generate_subjects_info_faculty("fi"):
      #      logger.error("Something went wrong while generating the subjects info.")
      #      return

        if not test_connection():
            logger.error("DB connection failed")
            return

        if not create_tables():
            logger.error("Table creation failed")
            return

        # Parse courses for specific faculty or all faculties
        if faculty:
            logger.info(f"Parsing courses for faculty: {faculty}")
            courses = parse_courses_for_faculty(faculty)
        else:
            logger.info("Parsing courses for all faculties")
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

if __name__ == "__main__":
    update_subjects(faculty='fi')
