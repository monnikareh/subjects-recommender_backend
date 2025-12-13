import os
import sys
from typing import List, Optional

import pandas as pd

# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from app.db.models import Course
from app.logger_definition import logger
from app.api_models import SubjectData


def find_course_in_database(course_code: str, database_courses: List[Course]) -> Optional[Course]:
    """
    Find a course in the database by matching course names.

    Args:
        course_code: Course code from PDF (e.g., "IA011")
        database_courses: List of Course objects from database

    Returns:
        Matching Course object or None if not found
    """

    for course in database_courses:
        if course.course_code == course_code:
            return course

    return None


def get_courses_as_subject_data(course_codes: List[str], database_courses: List[Course]) -> List[SubjectData]:
    """
    Fetch course information from database for given course codes and convert to SubjectData format.
    
    Args:
        course_codes: List of course codes (e.g., ["IA011", "IA012"])
        database_courses: List of Course objects from database
        
    Returns:
        List of SubjectData objects with course information
    """
    subjects = []
    
    if not course_codes:
        return subjects
    
    logger.info(f"Searching for {len(course_codes)} courses in database")
    
    for course_code in course_codes:
        course = find_course_in_database(course_code, database_courses)
        
        if course:
            # Use course name as the name, or course code if name is not available
            name = course.course_name or course.course_code
            
            # Use goals, outline, or learning_outcomes as description
            description = None
            if course.goals:
                description = course.goals
            elif course.outline:
                description = course.outline
            elif course.learning_outcomes:
                description = course.learning_outcomes
            
            # Use credits, default to 0 if not available
            credits = course.credits if course.credits is not None else 0
            
            subjects.append(SubjectData(
                name=f"{course_code} {name}",
                description=description,
                credits=credits
            ))
            logger.debug(f"Found course {course_code}: {name} ({credits} credits)")
        else:
            logger.warning(f"Course {course_code} not found in database")
    
    logger.info(f"Successfully converted {len(subjects)}/{len(course_codes)} courses to SubjectData")
    return subjects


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
        course_code = subject_name.split()[0] if (len(subject_name.split()) > 0) else ""
        matched_course = find_course_in_database(course_code, database_courses)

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


def calculate_dynamic_threshold(category_percentages, total_credits, num_categories, logger=None):
    """
    Calculate a dynamic threshold for depth categories and ensure at least one category ends up in depth.
    """
    if isinstance(category_percentages, (list, tuple)):
        series = pd.Series(category_percentages)
    else:
        series = category_percentages.copy()

    if len(series) == 0:
        return 0.15  # fallback

    # Base threshold scaling with total credits
    if total_credits >= 200:
        base_threshold = 0.20
    elif total_credits >= 120:
        base_threshold = 0.15
    elif total_credits >= 60:
        base_threshold = 0.12
    elif total_credits >= 30:
        base_threshold = 0.08
    elif total_credits >= 15:
        base_threshold = 0.05
    else:
        base_threshold = 0.03

    # Adjust by number of categories
    if num_categories >= 10:
        category_factor = 0.8
    elif num_categories >= 6:
        category_factor = 0.9
    elif num_categories <= 3:
        category_factor = 1.2
    else:
        category_factor = 1.0

    # Adaptive adjustment based on distribution
    max_percentage = series.max()
    if max_percentage > 0.5:
        adaptive_factor = 1.1
    elif max_percentage < 0.2:
        adaptive_factor = 0.9
    else:
        adaptive_factor = 1.0

    # initial dynamic threshold
    dynamic_threshold = base_threshold * category_factor * adaptive_factor

    # bounds we try to enforce
    LOWER_BOUND = 0.02
    UPPER_BOUND = 0.35

    # If the top category is smaller than LOWER_BOUND, relax the lower bound so it can become depth.
    if max_percentage < LOWER_BOUND:
        final_threshold = max(0.0, max_percentage)
    else:
        final_threshold = max(LOWER_BOUND, min(UPPER_BOUND, dynamic_threshold))
        # if clamping still leaves no category >= threshold, force threshold down to include top category
        if max_percentage < final_threshold:
            final_threshold = max_percentage * 0.999999

    if logger is not None:
        logger.info(f"Dynamic threshold calculation: base={base_threshold:.3f}, "
                    f"category_factor={category_factor:.3f}, adaptive_factor={adaptive_factor:.3f}, "
                    f"initial={dynamic_threshold:.3f}, final={final_threshold:.6f}")
    else:
        print(f"Dynamic threshold calculation: base={base_threshold:.3f}, "
              f"category_factor={category_factor:.3f}, adaptive_factor={adaptive_factor:.3f}, "
              f"initial={dynamic_threshold:.3f}, final={final_threshold:.6f}")

    return final_threshold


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