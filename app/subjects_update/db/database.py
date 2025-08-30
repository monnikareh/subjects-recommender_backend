from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import SQLAlchemyError
from app.logging import logger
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