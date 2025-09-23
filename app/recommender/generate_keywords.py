#!/usr/bin/env python3
"""
Script to generate keywords for all courses using spaCy and store them in the database.

This script extracts keywords from course descriptions, goals, outlines, and other text fields
using spaCy's natural language processing capabilities.
"""

import os
import sys
import re
from typing import List, Set, Optional
import spacy
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine, text

# Add the app directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from app.subjects_update.db.config import DATABASE_URL
from app.subjects_update.db.models import Course
from app.logger_definition import logger

try:
    nlp = spacy.load("en_core_web_sm")
    logger.info("Loaded Czech spaCy model: cs_core_news_sm")
except OSError:
    logger.error("No spaCy model found. Please install a model:")
    logger.error("python -m spacy download cs_core_news_sm")
    logger.error("or")
    logger.error("python -m spacy download en_core_web_sm")
    sys.exit(1)

# Database setup
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def clean_text(text: str) -> str:
    """Clean and preprocess text for keyword extraction."""
    if not text:
        return ""
    
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Remove common course codes and technical terms that aren't useful as keywords
    text = re.sub(r'\b[A-Z]{2,3}_[A-Z0-9_]+\b', '', text)  # Course codes like F_PREDM_KOD
    text = re.sub(r'\b\d+\s*(kredity|credits?)\b', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\b(semestr|semester)\s*\d+\b', '', text, flags=re.IGNORECASE)


    print(text)
    return text

def extract_keywords_from_text(text: str, max_keywords: int = 20) -> List[str]:
    """Extract keywords from text using spaCy."""
    if not text or len(text.strip()) < 10:
        return []
    
    # Clean the text
    cleaned_text = clean_text(text)
    if not cleaned_text:
        return []
    
    # Process with spaCy
    doc = nlp(cleaned_text)
    
    # Extract keywords based on different criteria
    keywords = set()
    
    # 1. Named entities (PERSON, ORG, GPE, etc.)
    for ent in doc.ents:
        if ent.label_ in ['PERSON', 'ORG', 'GPE', 'EVENT', 'WORK_OF_ART', 'LAW', 'LANGUAGE']:
            if len(ent.text.strip()) > 2 and len(ent.text.strip()) < 50:
                keywords.add(ent.text.strip().lower())
    
    # 2. Nouns and proper nouns
    for token in doc:
        if (token.pos_ in ['NOUN', 'PROPN'] and 
            not token.is_stop and 
            not token.is_punct and 
            not token.is_space and
            len(token.text) > 2 and
            not token.text.isdigit()):
            keywords.add(token.lemma_.lower())
    
    # 3. Important adjectives
    for token in doc:
        if (token.pos_ == 'ADJ' and 
            not token.is_stop and 
            not token.is_punct and
            len(token.text) > 3):
            keywords.add(token.lemma_.lower())
    
    # 4. Multi-word phrases (noun phrases)
    for chunk in doc.noun_chunks:
        if (len(chunk.text.split()) <= 3 and 
            len(chunk.text.strip()) > 3 and
            not any(token.is_stop for token in chunk) and
            not chunk.text.isdigit()):
            keywords.add(chunk.text.strip().lower())
    
    # Filter out very common words and short terms
    common_words = {
        'předmět', 'course', 'kurz', 'studium', 'student', 'studentka', 'studentů', 'studentek',
        'výuka', 'teaching', 'učení', 'learning', 'studijní', 'study', 'akademický', 'academic',
        'univerzita', 'university', 'fakulta', 'faculty', 'škola', 'school', 'vysoká', 'high',
        'masarykova', 'brno', 'česká', 'czech', 'republika', 'republic', 'evropská', 'european',
        'unie', 'union', 'rok', 'year', 'let', 'years', 'semestr', 'semester', 'kredit', 'credit',
        'kredity', 'credits', 'hodina', 'hour', 'hodin', 'hours', 'týden', 'week', 'týdny', 'weeks',
        'den', 'day', 'dny', 'days', 'místo', 'place', 'místa', 'places', 'čas', 'time', 'časy', 'times',
        'forma', 'form', 'formy', 'forms', 'typ', 'type', 'typy', 'types', 'způsob', 'way', 'způsoby', 'ways',
        'metoda', 'method', 'metody', 'methods', 'technika', 'technique', 'techniky', 'techniques',
        'problém', 'problem', 'problémy', 'problems', 'otázka', 'question', 'otázky', 'questions',
        'řešení', 'solution', 'řešení', 'solutions', 'výsledek', 'result', 'výsledky', 'results',
        'cíl', 'goal', 'cíle', 'goals', 'úkol', 'task', 'úkoly', 'tasks', 'úkol', 'assignment', 'úkoly', 'assignments'
    }
    
    # Filter keywords
    filtered_keywords = []
    for keyword in keywords:
        if (len(keyword) > 2 and 
            keyword not in common_words and
            not keyword.isdigit() and
            not re.match(r'^[a-z]+_[a-z]+$', keyword)):  # Skip snake_case terms
            filtered_keywords.append(keyword)
    
    # Sort by length (longer keywords first) and take top N
    filtered_keywords.sort(key=len, reverse=True)
    return filtered_keywords[:max_keywords]

def get_course_text_content(course: Course) -> str:
    """Extract all relevant text content from a course for keyword generation."""
    text_fields = [
        course.course_name_en,
        course.goals_en,
        course.outline_en,
        course.learning_outcomes_en,
    ]
    
    # Combine all non-empty text fields
    combined_text = " ".join([field for field in text_fields if field and field.strip()])
    return combined_text

def generate_keywords_for_course(course: Course) -> str:
    """Generate keywords for a single course."""
    try:
        # Get all text content from the course
        text_content = get_course_text_content(course)
        
        if not text_content or len(text_content.strip()) < 20:
            logger.warning(f"No sufficient text content for course {course.course_code}")
            return ""
        
        # Extract keywords
        keywords = extract_keywords_from_text(text_content, max_keywords=15)
        
        if not keywords:
            logger.warning(f"No keywords extracted for course {course.course_code}")
            return ""
        
        # Join keywords with comma and space
        keywords_str = ", ".join(keywords)
        logger.info(f"Generated {len(keywords)} keywords for course {course.course_code}")
        
        return keywords_str
        
    except Exception as e:
        logger.error(f"Error generating keywords for course {course.course_code}: {e}")
        return ""

def update_database_schema():
    """Add the keywords column to the database if it doesn't exist."""
    db = SessionLocal()
    try:
        # Check if keywords column exists
        result = db.execute(text("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name = 'courses' AND column_name = 'keywords'
        """))
        
        if not result.fetchone():
            # Add the keywords column
            db.execute(text("ALTER TABLE courses ADD COLUMN keywords TEXT"))
            db.commit()
            logger.info("Added keywords column to courses table")
        else:
            logger.info("Keywords column already exists in courses table")
            
    except Exception as e:
        logger.error(f"Error updating database schema: {e}")
        db.rollback()
    finally:
        db.close()

def generate_keywords_for_all_courses(batch_size: int = 100, faculty_filter: Optional[str] = None):
    """Generate keywords for all courses in the database."""
    db = SessionLocal()
    try:
        # Update database schema first
        update_database_schema()
        
        # Get all courses
        query = db.query(Course)
        if faculty_filter:
            query = query.filter(Course.faculty == faculty_filter)
        
        total_courses = query.count()
        logger.info(f"Processing {total_courses} courses for keyword generation")
        
        processed = 0
        updated = 0
        
        # Process courses in batches
        for offset in range(0, total_courses, batch_size):
            courses = query.offset(offset).limit(batch_size).all()
            
            for course in courses:
                try:

                    # Generate keywords
                    keywords = generate_keywords_for_course(course)
                    
                    if keywords:
                        course.keywords = keywords
                        updated += 1
                    
                    processed += 1
                    
                    if processed % 50 == 0:
                        logger.info(f"Processed {processed}/{total_courses} courses")
                        
                except Exception as e:
                    logger.error(f"Error processing course {course.course_code}: {e}")
                    processed += 1
                    continue
            
            # Commit batch
            db.commit()
            logger.info(f"Committed batch: {processed}/{total_courses} courses processed")
        
        logger.info(f"Keyword generation completed. Processed: {processed}, Updated: {updated}")
        
    except Exception as e:
        logger.error(f"Error in keyword generation process: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    # Run for all courses
    generate_keywords_for_all_courses()


