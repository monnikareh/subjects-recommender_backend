import os
import re
import sys
from typing import List, Optional

import pandas as pd

# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from app.db.models import Course
from app.logger_definition import logger


def find_course_in_database(course_name: str, database_courses: List[Course]) -> Optional[Course]:
    """
    Find a course in the database by matching course names.
    
    Args:
        course_name: Course name from PDF (e.g., "IA011 Introduction to Algorithms")
        database_courses: List of Course objects from database
        
    Returns:
        Matching Course object or None if not found
    """
    course_code_match = re.search(r'^([A-Z]+\d+[A-Za-z]*)', course_name.strip())
    if not course_code_match:
        return None
    
    course_code = course_code_match.group(1)

    # Try exact match first
    for course in database_courses:
        if course.course_code == course_code:
            return course
    
    # Try partial match on course name
    course_name_clean = course_name.lower().strip()
    for course in database_courses:
        if course.course_name and course_name_clean in course.course_name.lower():
            return course
        if course.course_name_en and course_name_clean in course.course_name_en.lower():
            return course
    
    return None

def categorize_subjects_from_database(df: pd.DataFrame, database_courses: List[Course]) -> pd.DataFrame:
    """
    Categorize subjects by looking up their categories in the database.
    
    Args:
        df: DataFrame with subjects from PDF
        database_courses: List of Course objects from database
        
    Returns:
        DataFrame with added 'Category' column
    """
    categories = []
    matched_courses = []
    unmatched_subjects = []
    
    logger.info(f"Starting database-based categorization for {len(df)} subjects")
    
    for _, row in df.iterrows():
        subject_name = row['Subject']
        matched_course = find_course_in_database(subject_name, database_courses)
        
        if matched_course and matched_course.category:
            categories.append(matched_course.category)
            matched_courses.append(matched_course.course_code)
            logger.debug(f"Matched '{subject_name}' to '{matched_course.course_code}' -> '{matched_course.category}'")
        else:
            categories.append("Uncategorized")
            unmatched_subjects.append(subject_name)
            logger.debug(f"No match found for '{subject_name}'")

    df['Category'] = categories
    df['Matched_Course_Code'] = [matched_courses[i] if i < len(matched_courses) else None for i in range(len(df))]
    
    logger.info(f"Database categorization complete:")
    logger.info(f"  - Matched: {len(matched_courses)} subjects")
    logger.info(f"  - Unmatched: {len(unmatched_subjects)} subjects")
    logger.info(f"  - Categories found: {len(set(categories))}")
    
    if unmatched_subjects:
        logger.warning(f"Unmatched subjects: {unmatched_subjects[:10]}{'...' if len(unmatched_subjects) > 10 else ''}")
    
    return df

def calculate_dynamic_threshold(category_percentages, total_credits, num_categories):
    """
    Calculate a dynamic threshold for depth categories based on:
    1. Total credits (more credits = higher threshold)
    2. Number of categories (more categories = lower threshold)
    3. Distribution of percentages (adaptive to data)
    """
    if len(category_percentages) == 0:
        return 0.15  # fallback
    
    # Base threshold that scales with total credits
    # More credits generally means more specialized curriculum
    if total_credits >= 200:
        base_threshold = 0.20  # 20% for very comprehensive programs
    elif total_credits >= 120:
        base_threshold = 0.15  # 15% for standard programs
    elif total_credits >= 60:
        base_threshold = 0.12  # 12% for shorter programs
    elif total_credits >= 30:
        base_threshold = 0.08  # 8% for early-stage programs (2-3 semesters)
    elif total_credits >= 15:
        base_threshold = 0.05  # 5% for first semester students
    else:
        base_threshold = 0.03  # 3% for very early stage (first few courses)
    
    # Adjust based on number of categories
    # More categories means we should be more selective about depth
    if num_categories >= 10:
        category_factor = 0.8  # Reduce threshold for many categories
    elif num_categories >= 6:
        category_factor = 0.9
    elif num_categories <= 3:
        category_factor = 1.2  # Increase threshold for few categories
    else:
        category_factor = 1.0
    
    # Adaptive adjustment based on distribution
    # If there's a clear dominant category, be more selective
    max_percentage = category_percentages.max()
    if max_percentage > 0.5:  # If one category has >50%
        adaptive_factor = 1.1  # Be more selective
    elif max_percentage < 0.2:  # If no category has >20%
        adaptive_factor = 0.9  # Be less selective
    else:
        adaptive_factor = 1.0
    
    # Calculate final threshold
    dynamic_threshold = base_threshold * category_factor * adaptive_factor
    
    # Ensure reasonable bounds (lowered minimum for early-stage students)
    dynamic_threshold = max(0.02, min(0.35, dynamic_threshold))
    
    logger.info(f"Dynamic threshold calculation: base={base_threshold:.2f}, "
                f"category_factor={category_factor:.2f}, adaptive_factor={adaptive_factor:.2f}, "
                f"final={dynamic_threshold:.2f}")
    
    return dynamic_threshold


def compute_tshape(df, min_percentage=None):
    """Compute T-shape metrics from categorized subjects."""
    total_credits = df['Credits'].sum()
    category_credits = df.groupby('Category')['Credits'].sum().sort_values(ascending=False)
    category_percentages = category_credits / total_credits

    # Exclude 'Uncategorized' when computing threshold/depth/breadth
    filtered_category_credits = category_credits.drop("Uncategorized", errors="ignore")
    filtered_category_percentages = filtered_category_credits / total_credits
    num_categories = len(filtered_category_percentages)

    # Calculate dynamic threshold if not provided
    if min_percentage is None:
        min_percentage = calculate_dynamic_threshold(
            filtered_category_percentages, total_credits, num_categories
        )

    logger.info(
        f"Using threshold: {min_percentage:.2f} for {num_categories} categories "
        f"(excluding Uncategorized), {total_credits} total credits"
    )

    # Depth categories only from filtered categories
    sorted_categories = filtered_category_percentages.sort_values(ascending=False)
    # Filter categories by threshold
    eligible_categories = [
        cat for cat in sorted_categories.index
        if sorted_categories[cat] >= min_percentage
    ]
    # Depth: take up to max_depth categories
    depth_categories = eligible_categories[:4]
    depth = filtered_category_credits[depth_categories].sum()

    # Breadth categories only from filtered categories
    breadth_categories = [
        cat for cat in filtered_category_credits.index if cat not in depth_categories
    ]
    breadth = len(breadth_categories)

    logger.info(
        f"T-shape results: {len(depth_categories)} depth categories, {breadth} breadth categories "
        f"(Uncategorized excluded from depth & breadth)"
    )

    return depth, breadth, depth_categories, breadth_categories, category_percentages, min_percentage