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
from typing import List, Dict, Tuple
import pandas as pd

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.db.database import SessionLocal, get_all_faculties
from app.db.models import Course
from app.logger_definition import logger
from app.courses_categorizer.bertopic_categorizer import BERTopicCategorizer, courses_to_dataframe


class CategoryAssigner:
    """
    Intelligent category assignment using semantic similarity.
    Reuses functionality from BERTopicCategorizer to avoid code duplication.
    """
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the intelligent category assigner reusing BERTopicCategorizer functionality.
        
        Args:
            embedding_model: Sentence transformer model to use (defaults to same as BERTopicCategorizer)
        """
        self.categorizer = BERTopicCategorizer(
            embedding_model=embedding_model,
            min_topic_size=1,
            use_predefined=False
        )
        self.category_embeddings = {}
        self.category_representatives = {}
        
        logger.info("✓ Initialized category assigner reusing BERTopicCategorizer functionality")

    def create_course_text(self, course: Course) -> str:
        """Create a comprehensive text representation of a course using BERTopicCategorizer's method."""
        courses_df = courses_to_dataframe([course])
        if courses_df.empty:
            return ""
        
        texts = self.categorizer.create_course_texts(courses_df)
        return texts[0] if texts else ""
    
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
        """Create embeddings for each category based on representative courses using BERTopicCategorizer's embedding model."""
        category_embeddings = {}
        
        if not self.categorizer.embedding_model:
            logger.error("Embedding model not available from BERTopicCategorizer")
            return category_embeddings
        
        for category, courses in category_representatives.items():
            try:
                courses_df = courses_to_dataframe(courses)
                if courses_df.empty:
                    logger.warning(f"No valid courses for category {category}")
                    continue
                
                category_texts = self.categorizer.create_course_texts(courses_df)
                
                category_texts = [text for text in category_texts if text and text.strip()]
                
                if not category_texts:
                    logger.warning(f"No valid texts for category {category}")
                    continue
                
                embeddings = self.categorizer.embedding_model.encode(category_texts)
                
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
        """Find the best category using semantic similarity with BERTopicCategorizer's embedding model."""
        course_text = self.create_course_text(course)
        
        if not course_text or course_text.strip() == "":
            logger.info(f"⚠️  No text content for course {course.course_code}, assigning to 'Other'")
            return "Other", 0.0
        
        if not self.categorizer.embedding_model:
            logger.error("Embedding model not available from BERTopicCategorizer")
            return "Other", 0.0
        
        try:
            course_embedding = self.categorizer.embedding_model.encode([course_text])
            
            category_names = list(category_embeddings.keys())
            category_embeddings_matrix = np.array([category_embeddings[cat] for cat in category_names])
            
            similarities = self.categorizer.embedding_model.similarity(course_embedding, category_embeddings_matrix)[0]
            
            best_category_idx = np.argmax(similarities)
            best_similarity = float(similarities[best_category_idx])
            best_category = category_names[best_category_idx]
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
                course_name = course.course_name_en or course.course_name or "Unknown"
                logger.info(f"🔄 Processing course {course.course_code}: '{course_name[:50]}...'")
                
                if category_embeddings:
                    best_category, confidence = self.find_best_category_semantic(course, category_embeddings)
                else:
                    best_category, confidence = self.find_best_category_text(course, category_representatives)
                
                if confidence < min_confidence:
                    logger.info(f"Low confidence ({confidence:.3f}) for course {course.course_code}, assigning to 'Other'")
                    best_category = "Other"
                    low_confidence_count += 1
                
                course.category = best_category
                updated_count += 1
                
                course_name = course.course_name_en or course.course_name or "Unknown"
                logger.info(f"📚 {course.course_code}: '{course_name[:50]}...' → '{best_category}' (confidence: {confidence:.3f})")
            
            db.commit()
            logger.info(f"✅ Successfully assigned categories to {updated_count} courses in faculty {faculty}")
            if low_confidence_count > 0:
                logger.info(f"  - {low_confidence_count} courses assigned to 'Other' due to low confidence")
            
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
    
    check_database_categories()
    
    assigner = CategoryAssigner()
    
    # Get all faculties
    all_faculties = get_all_faculties()
    # all_faculties = ['FI']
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
    
    logger.info("\n" + "="*50)
    check_database_categories()

main()