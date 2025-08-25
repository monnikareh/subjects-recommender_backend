from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import SQLAlchemyError
from app.db.config import DATABASE_URL
from app.db.data_processor import parse_courses
import logging

from app.db.models import Course

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
        from app.db.models import Base
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
        return True
    except SQLAlchemyError as e:
        logger.error(f"Error creating database tables: {e}")
        return False


def save_courses_to_database(courses):
    """Save parsed courses to the database"""
    db = SessionLocal()
    try:
        # Clear existing courses
        db.query(Course).delete()

        # Add new courses
        for course in courses:
            db.add(course)

        db.commit()
        print(f"Successfully saved {len(courses)} courses to database")
    except Exception as e:
        print(f"Error saving courses to database: {e}")
        db.rollback()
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

# For direct script execution (not needed for FastAPI)
if __name__ == "__main__":
    # Test connection first
    if not test_connection():
        logger.error("Cannot proceed without database connection")
        exit(1)
    
    # Create tables
    if not create_tables():
        logger.error("Cannot proceed without creating tables")
        exit(1)

    # Parse courses and insert into database
    logger.info("Starting to parse courses...")
    courses = parse_courses()
    
    if courses:
        logger.info(f"Parsed {len(courses)} courses, saving to database...")
        save_courses_to_database(courses)
    else:
        logger.warning("No courses parsed, database will remain empty")