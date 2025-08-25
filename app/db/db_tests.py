#!/usr/bin/env python3
"""
Setup Verification Script for Subjects Recommender

This script verifies that all components of the database setup are working correctly.
"""

import os
import sys
import logging
from pathlib import Path

# Add the app directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "app"))

from app.db.database import test_connection, create_tables, SessionLocal
from app.db.models import Course
from app.api import app

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_database_connection():
    """Check if database connection is working"""
    logger.info("🔌 Testing database connection...")
    if test_connection():
        logger.info("✅ Database connection successful")
        return True
    else:
        logger.error("❌ Database connection failed")
        return False

def check_database_tables():
    """Check if database tables exist and can be created"""
    logger.info("📋 Checking database tables...")
    try:
        if create_tables():
            logger.info("✅ Database tables are ready")
            return True
        else:
            logger.error("❌ Failed to create database tables")
            return False
    except Exception as e:
        logger.error(f"❌ Error checking tables: {e}")
        return False

def check_database_data():
    """Check if database contains data"""
    logger.info("📊 Checking database data...")
    try:
        db = SessionLocal()
        course_count = db.query(Course).count()
        db.close()
        
        if course_count > 0:
            logger.info(f"✅ Database contains {course_count} courses")
            return True
        else:
            logger.warning("⚠️  Database is empty")
            return False
    except Exception as e:
        logger.error(f"❌ Error checking data: {e}")
        return False

def check_fastapi_app():
    """Check if FastAPI app can be imported and configured"""
    logger.info("🚀 Checking FastAPI application...")
    try:
        # Check if app has the expected attributes
        if hasattr(app, 'routes') and hasattr(app, 'openapi'):
            logger.info("✅ FastAPI application is properly configured")
            return True
        else:
            logger.error("❌ FastAPI application is missing expected attributes")
            return False
    except Exception as e:
        logger.error(f"❌ Error checking FastAPI app: {e}")
        return False

def check_faculty_distribution():
    """Check faculty distribution in the database"""
    logger.info("🏛️  Checking faculty distribution...")
    try:
        db = SessionLocal()
        faculties = db.query(Course.faculty).distinct().all()
        faculty_list = [f[0] for f in faculties if f[0]]
        
        logger.info(f"✅ Found {len(faculty_list)} faculties: {', '.join(faculty_list)}")
        
        # Show course count per faculty
        for faculty in faculty_list:
            count = db.query(Course).filter(Course.faculty == faculty).count()
            logger.info(f"   📚 {faculty}: {count} courses")
        
        db.close()
        return True
    except Exception as e:
        logger.error(f"❌ Error checking faculty distribution: {e}")
        return False

def main():
    """Main verification function"""
    logger.info("🔍 Starting comprehensive setup verification...")
    logger.info("=" * 60)
    
    checks = [
        ("Database Connection", check_database_connection),
        ("Database Tables", check_database_tables),
        ("Database Data", check_database_data),
        ("FastAPI Application", check_fastapi_app),
        ("Faculty Distribution", check_faculty_distribution),
    ]
    
    results = []
    for check_name, check_func in checks:
        logger.info(f"\n🔍 Running: {check_name}")
        try:
            result = check_func()
            results.append((check_name, result))
        except Exception as e:
            logger.error(f"❌ Unexpected error in {check_name}: {e}")
            results.append((check_name, False))
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("📋 VERIFICATION SUMMARY")
    logger.info("=" * 60)
    
    passed = 0
    total = len(results)
    
    for check_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        logger.info(f"{status} - {check_name}")
        if result:
            passed += 1
    
    logger.info(f"\n📊 Results: {passed}/{total} checks passed")
    
    if passed == total:
        logger.info("🎉 All checks passed! Your setup is ready to use.")
        logger.info("\n🚀 You can now:")
        logger.info("   • Run the FastAPI app: python app/main.py")
        logger.info("   • Use the database management tools:")
        logger.info("     - python manage_db.py status")
        logger.info("     - python manage_db.py search 'query'")
        logger.info("   • Re-seed the database: python seed_database.py")
    else:
        logger.error("💥 Some checks failed. Please review the errors above.")
        logger.info("\n🔧 Troubleshooting tips:")
        logger.info("   • Ensure PostgreSQL is running: docker ps | grep postgres")
        logger.info("   • Check database connection: python manage_db.py status")
        logger.info("   • Review the DATABASE_README.md for setup instructions")
    
    return passed == total

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("⏹️  Verification interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"💥 Unexpected error during verification: {e}")
        sys.exit(1)
