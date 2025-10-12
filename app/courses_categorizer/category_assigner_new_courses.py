#!/usr/bin/env python3
"""
Intelligent script to assign categories to courses without categories using semantic similarity.

This script:
1. Finds courses without categories
2. For each faculty, gets existing categories and their representative courses
3. Uses sentence transformers to compute semantic similarity
4. Assigns the most similar category to each uncategorized course
5. Updates the database with the intelligent category assignments
"""

import os
import sys
import numpy as np
from typing import List, Dict, Tuple, Optional
import pandas as pd
import re

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.db.database import SessionLocal, get_all_faculties
from app.db.models import Course
from app.logger_definition import logger
from app.recommender.embedder import get_embedding_manager, compute_semantic_similarity


class CategoryAssigner:
    """
    Intelligent category assignment using semantic similarity.
    Leverages the existing embedding infrastructure from the recommender system.
    """
    
    def __init__(self):
        """
        Initialize the intelligent category assigner using existing embedder.
        """
        self.embedding_manager = get_embedding_manager()
        self.category_embeddings = {}
        self.category_representatives = {}
        
        logger.info("✓ Initialized category assigner using existing embedding infrastructure")
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for better similarity matching."""
        if not text or pd.isna(text):
            return ""
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove special characters but keep spaces and basic punctuation
        text = re.sub(r'[^\w\s\-\.]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def create_course_text(self, course: Course) -> str:
        """Create a comprehensive text representation of a course using the embedder's method."""
        # Use the same method as the embedder for consistency
        return self.embedding_manager.create_course_text(course)
    
    def get_category_representatives(self, faculty: str) -> Dict[str, List[Course]]:
        """Get representative courses for each category in a faculty."""
        db = SessionLocal()
        try:
            # Get all courses with categories for this faculty
            categorized_courses = db.query(Course).filter(
                Course.faculty == faculty,
                Course.category.isnot(None),
                Course.category != ''
            ).all()
            
            # Group by category
            category_representatives = {}
            for course in categorized_courses:
                category = course.category
                if category not in category_representatives:
                    category_representatives[category] = []
                category_representatives[category].append(course)
            
            logger.info(f"Faculty {faculty}: Found {len(category_representatives)} categories with representatives")
            for category, courses in category_representatives.items():
                logger.info(f"  - {category}: {len(courses)} courses")
            
            return category_representatives
            
        except Exception as e:
            logger.error(f"Error getting category representatives for faculty {faculty}: {e}")
            return {}
        finally:
            db.close()
    
    def create_category_embeddings(self, category_representatives: Dict[str, List[Course]]) -> Dict[str, np.ndarray]:
        """Create embeddings for each category based on representative courses."""
        category_embeddings = {}
        
        for category, courses in category_representatives.items():
            try:
                # Create text representations for all courses in this category
                category_texts = []
                for course in courses:
                    course_text = self.create_course_text(course)
                    if course_text and course_text.strip():
                        category_texts.append(course_text)
                
                if not category_texts:
                    logger.warning(f"No valid texts for category {category}")
                    continue
                
                # Use the embedder's model to create embeddings
                embeddings = self.embedding_manager.embedding_model.encode(category_texts)
                
                # Average the embeddings to get a category representation
                category_embedding = np.mean(embeddings, axis=0)
                category_embeddings[category] = category_embedding
                
                logger.debug(f"Created embedding for category {category} from {len(category_texts)} courses")
                
            except Exception as e:
                logger.error(f"Error creating embedding for category {category}: {e}")
                continue
        
        logger.info(f"Created embeddings for {len(category_embeddings)} categories")
        return category_embeddings
    
    def find_best_category_semantic(self, course: Course, category_embeddings: Dict[str, np.ndarray]) -> Tuple[str, float]:
        """Find the best category using semantic similarity with the embedder's compute_semantic_similarity function."""
        course_text = self.create_course_text(course)
        
        if not course_text or course_text.strip() == "":
            logger.info(f"⚠️  No text content for course {course.course_code}, assigning to 'Other'")
            return "Other", 0.0
        
        try:
            # Use the embedder's semantic similarity function for consistency
            similarities = {}
            for category, category_embedding in category_embeddings.items():
                category_text = f"Category: {category}"
                similarity = compute_semantic_similarity(course_text, category_text, course.id)
                similarities[category] = similarity
            
            # Find the best match
            best_category = max(similarities, key=similarities.get)
            best_similarity = similarities[best_category]
            
            # Log the top 3 similarities for debugging
            sorted_similarities = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
            top_3 = sorted_similarities[:3]
            logger.info(f"🔍 {course.course_code} similarity scores: {', '.join([f'{cat}: {sim:.3f}' for cat, sim in top_3])}")
            
            return best_category, best_similarity
            
        except Exception as e:
            logger.error(f"Error calculating semantic similarity for course {course.course_code}: {e}")
            return "Other", 0.0
    
    def find_best_category_text(self, course: Course, category_representatives: Dict[str, List[Course]]) -> Tuple[str, float]:
        """Fallback method using simple text matching."""
        course_text = self.create_course_text(course)
        course_words = set(course_text.lower().split())
        
        best_category = "Other"
        best_score = 0.0
        
        for category, courses in category_representatives.items():
            # Collect all words from representative courses
            category_words = set()
            for rep_course in courses:
                rep_text = self.create_course_text(rep_course)
                category_words.update(rep_text.lower().split())
            
            # Calculate word overlap
            if category_words:
                overlap = len(course_words.intersection(category_words))
                total_words = len(course_words.union(category_words))
                score = overlap / total_words if total_words > 0 else 0.0
                
                if score > best_score:
                    best_score = score
                    best_category = category
        
        return best_category, best_score
    
    def assign_categories(self, faculty: str, min_confidence: float = 0.3) -> int:
        """Assign categories to uncategorized courses using intelligent matching."""
        logger.info(f"=== Processing faculty: {faculty} ===")
        
        # Get category representatives
        category_representatives = self.get_category_representatives(faculty)
        
        if not category_representatives:
            logger.warning(f"No existing categories found for faculty {faculty}. Skipping.")
            return 0
        
        # Get uncategorized courses and keep the session open
        db = SessionLocal()
        try:
            uncategorized_courses = db.query(Course).filter(
                Course.faculty == faculty,
                (Course.category.is_(None) | (Course.category == ''))
            ).all()
            
            if not uncategorized_courses:
                logger.info(f"No uncategorized courses found for faculty {faculty}")
                return 0
            
            logger.info(f"Found {len(uncategorized_courses)} uncategorized courses")
            
            # Create category embeddings using the embedder
            category_embeddings = self.create_category_embeddings(category_representatives)
            
            # Log available categories
            available_categories = list(category_embeddings.keys())
            logger.info(f"📋 Available categories for assignment: {', '.join(available_categories)}")
            
            # Assign categories
            updated_count = 0
            low_confidence_count = 0
            
            for course in uncategorized_courses:
                # Log course being processed
                course_name = course.course_name_en or course.course_name or "Unknown"
                logger.info(f"🔄 Processing course {course.course_code}: '{course_name[:50]}...'")
                
                if category_embeddings:
                    # Use semantic similarity with embedder
                    best_category, confidence = self.find_best_category_semantic(course, category_embeddings)
                else:
                    # Use text matching fallback
                    best_category, confidence = self.find_best_category_text(course, category_representatives)
                
                # Check confidence threshold
                if confidence < min_confidence:
                    logger.info(f"Low confidence ({confidence:.3f}) for course {course.course_code}, assigning to 'Other'")
                    best_category = "Other"
                    low_confidence_count += 1
                
                # Update the course in the database
                course.category = best_category
                updated_count += 1
                
                # Log each assignment with course details
                course_name = course.course_name_en or course.course_name or "Unknown"
                logger.info(f"📚 {course.course_code}: '{course_name[:50]}...' → '{best_category}' (confidence: {confidence:.3f})")
            
            # Commit all changes to the database
            db.commit()
            logger.info(f"✅ Successfully assigned categories to {updated_count} courses in faculty {faculty}")
            if low_confidence_count > 0:
                logger.info(f"  - {low_confidence_count} courses assigned to 'Other' due to low confidence")
            
            # Verify the changes were saved
            logger.info("🔍 Verifying database changes...")
            verification_count = db.query(Course).filter(
                Course.faculty == faculty,
                Course.category.isnot(None),
                Course.category != ''
            ).count()
            logger.info(f"📊 Total courses with categories in {faculty}: {verification_count}")
            
        except Exception as e:
            logger.error(f"Error assigning categories for faculty {faculty}: {e}")
            db.rollback()
            updated_count = 0
        finally:
            db.close()
        
        return updated_count


def check_database_categories():
    """Check current state of categories in database."""
    logger.info("🔍 Checking current database state...")
    
    db = SessionLocal()
    try:
        # Check total courses
        total_courses = db.query(Course).count()
        logger.info(f"📊 Total courses in database: {total_courses}")
        
        # Check courses with categories
        categorized_courses = db.query(Course).filter(
            Course.category.isnot(None),
            Course.category != ''
        ).count()
        logger.info(f"📊 Courses with categories: {categorized_courses}")
        
        # Check uncategorized courses
        uncategorized_courses = db.query(Course).filter(
            (Course.category.is_(None) | (Course.category == ''))
        ).count()
        logger.info(f"📊 Uncategorized courses: {uncategorized_courses}")
        
        # Check by faculty
        faculties = get_all_faculties()
        for faculty in faculties:
            faculty_total = db.query(Course).filter(Course.faculty == faculty).count()
            faculty_categorized = db.query(Course).filter(
                Course.faculty == faculty,
                Course.category.isnot(None),
                Course.category != ''
            ).count()
            logger.info(f"📊 {faculty}: {faculty_categorized}/{faculty_total} courses categorized")
        
    except Exception as e:
        logger.error(f"Error checking database state: {e}")
    finally:
        db.close()


def main():
    """Main function to run intelligent category assignment."""
    logger.info("🚀 Starting intelligent category assignment")
    
    # Check initial state
    check_database_categories()
    
    # Initialize the assigner
    assigner = CategoryAssigner()
    
    # Get all faculties
    # all_faculties = get_all_faculties()
    all_faculties = ['FI']
    if not all_faculties:
        logger.error("No faculties found")
        return
    
    logger.info(f"Found {len(all_faculties)} faculties: {all_faculties}")
    
    total_updated = 0
    
    for faculty in all_faculties:
        try:
            updated_count = assigner.assign_categories(faculty)
            total_updated += updated_count
        except Exception as e:
            logger.error(f"Failed to process faculty {faculty}: {e}")
            continue
    
    logger.info(f"🎉 Category assignment for new courses complete! Updated {total_updated} courses total")
    
    # Check final state
    logger.info("\n" + "="*50)
    check_database_categories()


if __name__ == "__main__":
    main()
