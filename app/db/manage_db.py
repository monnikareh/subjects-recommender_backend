#!/usr/bin/env python3
"""
Database Management Script for Subjects Recommender

This script provides common database management operations.
"""

import os
import sys
import logging
from pathlib import Path

# Add the app directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "app"))

from app.db.database import test_connection, SessionLocal
from app.db.models import Course

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_database_status():
    """Check database connection and basic stats"""
    logger.info("Checking database status...")
    
    if not test_connection():
        logger.error("❌ Database connection failed")
        return False
    
    logger.info("✅ Database connection successful")
    
    db = SessionLocal()
    try:
        course_count = db.query(Course).count()
        logger.info(f"📊 Total courses in database: {course_count}")
        
        if course_count > 0:
            # Get faculty distribution
            faculties = db.query(Course.faculty).distinct().all()
            faculty_list = [f[0] for f in faculties if f[0]]
            logger.info(f"🏛️  Faculties represented: {', '.join(faculty_list)}")
            
            # Show some recent courses
            recent_courses = db.query(Course).order_by(Course.id.desc()).limit(5).all()
            logger.info("📚 Recent courses:")
            for course in recent_courses:
                logger.info(f"  - {course.course_code}: {course.course_name}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error checking database status: {e}")
        return False
    finally:
        db.close()

def clear_database():
    """Clear all courses from the database"""
    logger.info("Clearing database...")
    
    db = SessionLocal()
    try:
        count = db.query(Course).count()
        db.query(Course).delete()
        db.commit()
        logger.info(f"✅ Cleared {count} courses from database")
        return True
    except Exception as e:
        logger.error(f"Error clearing database: {e}")
        db.rollback()
        return False
    finally:
        db.close()

def search_courses(query, limit=10):
    """Search for courses by name or code"""
    logger.info(f"Searching for courses matching: '{query}'")
    
    db = SessionLocal()
    try:
        courses = db.query(Course).filter(
            (Course.course_name.ilike(f"%{query}%")) |
            (Course.course_code.ilike(f"%{query}%"))
        ).limit(limit).all()
        
        if courses:
            logger.info(f"Found {len(courses)} courses:")
            for course in courses:
                logger.info(f"  - {course.course_code}: {course.course_name} ({course.faculty})")
        else:
            logger.info("No courses found matching the query")
            
        return courses
        
    except Exception as e:
        logger.error(f"Error searching courses: {e}")
        return []
    finally:
        db.close()

def show_help():
    """Show help information"""
    print("""
Database Management Script

Usage: python manage_db.py [command] [options]

Commands:
  status              Check database connection and stats
  clear               Clear all courses from database
  search <query>      Search for courses by name or code
  help                Show this help message

Examples:
  python manage_db.py status
  python manage_db.py clear
  python manage_db.py search "mathematics"
  python manage_db.py search "FI"
""")

def main():
    """Main function"""
    if len(sys.argv) < 2:
        show_help()
        return
    
    command = sys.argv[1].lower()
    
    if command == "status":
        check_database_status()
    elif command == "clear":
        response = input("Are you sure you want to clear all courses? (yes/no): ")
        if response.lower() == "yes":
            clear_database()
        else:
            logger.info("Operation cancelled")
    elif command == "search":
        if len(sys.argv) < 3:
            logger.error("Please provide a search query")
            return
        query = sys.argv[2]
        search_courses(query)
    elif command == "help":
        show_help()
    else:
        logger.error(f"Unknown command: {command}")
        show_help()

if __name__ == "__main__":
    main()
