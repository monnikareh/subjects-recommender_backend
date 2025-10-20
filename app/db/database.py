import os
from typing import Optional, List, Any

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import SQLAlchemyError
from app.logger_definition import logger
from app.db.models import Base, Course, Feedback

load_dotenv()

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
DB_NAME = os.getenv("DB_NAME", "university_db")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

ENVIRONMENT = os.getenv("ENVIRONMENT", "development")

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=300,
    echo=False,
    pool_size=10,
    max_overflow=20,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def create_tables():
    """Create all tables in the database only if they don't exist"""
    try:
        # Check if tables already exist
        inspector = inspect(engine)
        existing_tables = inspector.get_table_names()
        
        # Only create tables if they don't exist
        if not existing_tables:
            Base.metadata.create_all(bind=engine)
            logger.info("Database tables created successfully")
        else:
            logger.info(f"Tables already exist: {existing_tables}")
            # Still ensure all tables are created (in case of new tables added)
            Base.metadata.create_all(bind=engine)
            logger.info("Ensured all tables exist")
        
        return True
    except SQLAlchemyError as e:
        logger.error(f"Error creating database tables: {e}")
        return False


def save_courses_to_database(courses):
    """Save parsed courses to the database by updating existing courses or adding new ones"""
    db = SessionLocal()
    updated_count = 0
    added_count = 0
    
    try:
        print(f"Processing {len(courses)} courses...")
        
        for course in courses:
            # Check if course already exists (using course_code as unique identifier)
            existing_course = db.query(Course).filter(Course.course_code == course.course_code).first()
            
            if existing_course:
                # Update existing course
                for attr in ['course_name', 'credits', 'faculty', 'semester', 'category', 
                           'is_offered', 'study_type', 'fields_of_study', 'prerequisites', 
                           'description', 'content', 'objectives', 'requirements']:
                    if hasattr(course, attr) and hasattr(existing_course, attr):
                        setattr(existing_course, attr, getattr(course, attr))
                updated_count += 1
                print(f"Updated course: {course.course_code}")
            else:
                # Add new course
                db.add(course)
                added_count += 1
                print(f"Added new course: {course.course_code}")

        db.commit()
        print(f"Successfully processed {len(courses)} courses: {updated_count} updated, {added_count} added")
        
    except Exception as e:
        print(f"Error saving courses to database: {e}")
        db.rollback()
        raise
    finally:
        db.close()

def save_not_existing_courses(courses):
    """Save parsed courses to the database if they do not exist"""
    db = SessionLocal()
    added_count = 0

    try:
        print(f"Processing {len(courses)} courses...")

        for course in courses:
            existing_course = db.query(Course).filter(Course.course_code == course.course_code).first()

            if not existing_course:
                db.add(course)
                added_count += 1
                print(f"Added new course: {course.course_code}")

        if added_count > 0:
            db.commit()
            print(f"Successfully processed {len(courses)} courses: {added_count} added")

    except Exception as e:
        print(f"Error saving courses to database: {e}")
        db.rollback()
        raise
    finally:
        db.close()

def get_courses_from_database(
                              faculty: Optional[str] = None,
                              semesters: Optional[list[str]] = None,
                              limit: Optional[int] = None, is_offered: Optional[bool] = None) -> list[Any] | list[type[Course]]:
    """
    Retrieve courses from the database with optional filtering.

    Args:
        faculty: Filter by specific faculty (e.g., 'FI', 'FF', 'ESF')
        semester: Filter by specific semester
        limit: Limit number of courses returned
    Returns:
        List of Course objects
    """
    db = SessionLocal()
    try:
        query = db.query(Course)

        if is_offered:
            query = query.filter(Course.is_offered == 'Ano')
        # Filter by faculty if specified
        if faculty and faculty != 'All':
            query = query.filter(Course.faculty == faculty)

        # Filter by semester if specified
        if semesters:
            query = query.filter(Course.semester.in_(semesters))

        # Limit results if specified
        if limit:
            query = query.limit(limit)

        courses = query.all()
        logger.info(f"Retrieved {len(courses)} courses from database")

        return courses

    except Exception as e:
        logger.error(f"Error retrieving courses from database: {e}")
        return []
    finally:
        db.close()


def get_all_faculties() -> List[str]:
    """
    Get all unique faculties from the database.
    
    Returns:
        List of faculty names
    """
    db = SessionLocal()
    try:
        faculties = db.query(Course.faculty).distinct().all()
        faculty_list = [f[0] for f in faculties if f[0]]
        logger.info(f"Found {len(faculty_list)} faculties: {', '.join(faculty_list)}")
        return faculty_list
    except Exception as e:
        logger.error(f"Error retrieving faculties from database: {e}")
        return []
    finally:
        db.close()


def courses_to_dataframe(courses: List[Course]) -> pd.DataFrame:
    """
    Convert Course ORM objects to a Pandas DataFrame including all columns.

    Args:
        courses (List[Course]): List of Course ORM objects

    Returns:
        pd.DataFrame: DataFrame containing all course attributes
    """
    if not courses:
        logger.warning("No courses provided to convert.")
        return pd.DataFrame()

    # Get all column names from SQLAlchemy model
    mapper = inspect(Course)
    column_names = [column.key for column in mapper.columns]

    data = []
    for course in courses:
        row = {}
        for col in column_names:
            value = getattr(course, col)
            # replace None with empty string to avoid NaN if you prefer
            row[col] = value if value is not None else ""
        data.append(row)

    df = pd.DataFrame(data, columns=column_names)
    logger.info(f"Converted {len(courses)} courses to DataFrame with {len(column_names)} columns")
    return df

def update_courses_in_database(courses_data: list[dict]) -> int:
    """
    Update existing courses in the database with new data.

    Args:
        courses_data: List of dictionaries, each containing at least:
                      - 'course_code'
                      - 'faculty'
                      - 'semester'
                      and any other fields to update.

    Returns:
        Number of courses updated.
    """
    db = SessionLocal()
    updated_count = 0
    try:
        for course_dict in courses_data:
            course_code = course_dict.get("course_code")
            faculty = course_dict.get("faculty")
            semester = course_dict.get("semester")

            if not (course_code and faculty and semester):
                logger.warning(f"Skipping course update due to missing keys: {course_dict}")
                continue

            course: Course | None = (
                db.query(Course)
                .filter(
                    Course.course_code == course_code,
                    Course.faculty == faculty,
                    Course.semester == semester
                )
                .first()
            )

            if course:
                for key, value in course_dict.items():
                    if hasattr(course, key) and key not in ["id"]:
                        setattr(course, key, value)
                updated_count += 1
            else:
                logger.warning(f"Course not found for update: {course_code}, {faculty}, {semester}")

        db.commit()
        logger.info(f"Updated {updated_count} courses in database")
        return updated_count
    except Exception as e:
        db.rollback()
        logger.error(f"Error updating courses in database: {e}")
        return updated_count
    finally:
        db.close()


# Test database connection
def test_connection():
    """Test the database connection"""
    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT 1"))
            result.fetchone()  # Consume the result
            logger.info("Database connection successful")
            return True
    except SQLAlchemyError as e:
        logger.error(f"Database connection failed: {e}")
        return False