from typing import Optional, List, Any

import pandas as pd
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import SQLAlchemyError
from app.logger_definition import logger
from app.subjects_update.db.config import DATABASE_URL
from app.subjects_update.db.models import Base, Course

# PostgreSQL-only configuration
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,  # Verify connection before use
    pool_recycle=300,    # Recycle connections every 5 minutes
    echo=False,  # Set to True for SQL debugging
    pool_size=10,  # Connection pool size
    max_overflow=20,  # Maximum overflow connections
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create tables
def create_tables():
    """Create all tables in the database"""
    try:
        # Drop existing tables first to handle schema changes
        Base.metadata.drop_all(bind=engine)
        logger.info("Dropped existing tables")
        
        # Create new tables with updated schema
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
        return True
    except SQLAlchemyError as e:
        logger.error(f"Error creating database tables: {e}")
        return False


def save_courses_to_database(courses):
    """Save parsed courses to the database by clearing existing data first"""
    db = SessionLocal()
    try:
        # Clear all existing courses first
        print("Clearing existing courses from database...")
        db.query(Course).delete()
        db.commit()
        
        # Now insert all new courses
        print(f"Inserting {len(courses)} new courses...")
        for course in courses:
            db.add(course)

        db.commit()
        print(f"Successfully saved {len(courses)} courses to database")
    except Exception as e:
        print(f"Error saving courses to database: {e}")
        db.rollback()
        raise
    finally:
        db.close()

def get_courses_from_database(
                              faculty: Optional[str] = None,
                              semester: Optional[str] = None,
                              limit: Optional[int] = None) -> list[Any] | list[type[Course]]:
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

        # Filter by faculty if specified
        if faculty:
            query = query.filter(Course.faculty == faculty)

        # Filter by semester if specified
        if semester:
            query = query.filter(Course.semester == semester)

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