from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from pathlib import Path

# Database URL - using relative path from the app directory
db_path = Path(__file__).parent.parent / "courses.db"
DATABASE_URL = f"sqlite:///{db_path}"

# Create engine
engine = create_engine(
    DATABASE_URL, 
    connect_args={"check_same_thread": False}  # Needed for SQLite with FastAPI
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create tables
from app.db.models import Base
Base.metadata.create_all(bind=engine)

# Function to get database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# For direct script execution (not needed for FastAPI)
if __name__ == "__main__":
    from app.db.data_processor import parse_courses
    
    # Parse courses and insert into database
    courses = parse_courses()
    
    db = SessionLocal()
    try:
        db.add_all(courses)
        db.commit()
        print(f"Inserted {len(courses)} courses into the database.")
    except Exception as e:
        print(f"Error inserting courses: {e}")
        db.rollback()
    finally:
        db.close()