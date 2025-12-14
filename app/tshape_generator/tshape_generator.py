"""
This T-shape generation code builds upon the thesis of Mgr. Dominika Rybárová Student Skill Assessment via T-Shape Visualization (https://is.muni.cz/auth/th/er64i/).
"""
import os
import sys
from typing import List, Optional

import pandas as pd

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


def calculate_dynamic_threshold(category_percentages, total_credits, num_categories, category_credits=None,
                                logger=None):
    """
    Calculate a dynamic threshold for depth categories and ensure at least one category ends up in depth.
    Uses a similar approach to compute_targets: base + scale * ratio formula, ensuring depth dominates breadth.
    Also considers credit gaps to identify natural breaks in the distribution.
    """
    if isinstance(category_percentages, (list, tuple)):
        series = pd.Series(category_percentages)
    else:
        series = category_percentages.copy()

    if len(series) == 0:
        return 0.15

    sorted_percentages = series.sort_values(ascending=False)
    max_percentage = sorted_percentages.iloc[0] if len(sorted_percentages) > 0 else 0

    # Analyze credit gaps if category_credits is provided
    gap_based_threshold = None
    if category_credits is not None:
        if isinstance(category_credits, pd.Series):
            credits_series = category_credits.copy()
        elif isinstance(category_credits, (list, tuple)):
            # If it's a list, assume it's in the same order as sorted_percentages
            credits_series = pd.Series(category_credits, index=sorted_percentages.index)
        else:
            credits_series = category_credits.copy()

        # Ensure credits are aligned with percentages by index
        if isinstance(credits_series, pd.Series) and isinstance(sorted_percentages, pd.Series):
            # Sort both by credits descending to find gaps
            sorted_credits = credits_series.sort_values(ascending=False)

            if len(sorted_credits) > 1:
                # Calculate gaps between consecutive categories (sorted by credits)
                gaps = []
                credit_indices = sorted_credits.index.tolist()

                for i in range(len(sorted_credits) - 1):
                    current_idx = credit_indices[i]
                    next_idx = credit_indices[i + 1]
                    current_credits = sorted_credits.iloc[i]
                    next_credits = sorted_credits.iloc[i + 1]
                    gap = current_credits - next_credits
                    gap_ratio = gap / current_credits if current_credits > 0 else 0

                    # Get corresponding percentages (use original series, not sorted, to preserve index mapping)
                    current_pct = series.get(current_idx, 0)
                    next_pct = series.get(next_idx, 0)

                    gaps.append({
                        'index': i,
                        'gap': gap,
                        'gap_ratio': gap_ratio,
                        'current_credits': current_credits,
                        'next_credits': next_credits,
                        'current_percentage': current_pct,
                        'next_percentage': next_pct,
                        'current_category': current_idx,
                        'next_category': next_idx
                    })

                # Find significant gaps (large absolute gap or large relative gap)
                # A significant gap indicates a natural break between depth and breadth
                significant_gaps = []
                for gap_info in gaps:
                    # Consider gap significant if:
                    # 1. Absolute gap is >= 5 credits, OR
                    # 2. Relative gap is >= 40% of the larger category
                    if gap_info['gap'] >= 5 or gap_info['gap_ratio'] >= 0.4:
                        significant_gaps.append(gap_info)

                # If we found significant gaps, use the one with the largest gap (most significant break)
                if significant_gaps:
                    # Sort by gap size (absolute gap) descending, then by relative gap
                    significant_gaps.sort(key=lambda x: (x['gap'], x['gap_ratio']), reverse=True)
                    best_gap = significant_gaps[0]
                    # Set threshold just above the category after the gap
                    # This ensures all categories before the gap are in depth
                    gap_based_threshold = best_gap['next_percentage'] * 1.01  # Slightly above to exclude it
                    if logger is not None:
                        logger.info(f"Found significant credit gap: {best_gap['gap']:.1f} credits "
                                    f"({best_gap['gap_ratio'] * 100:.1f}% relative) between "
                                    f"{best_gap['current_category']} ({best_gap['current_credits']:.0f} credits) and "
                                    f"{best_gap['next_category']} ({best_gap['next_credits']:.0f} credits). "
                                    f"Gap-based threshold: {gap_based_threshold:.6f}")
                    else:
                        print(f"Found significant credit gap: {best_gap['gap']:.1f} credits "
                              f"({best_gap['gap_ratio'] * 100:.1f}% relative) between "
                              f"{best_gap['current_category']} and {best_gap['next_category']}. "
                              f"Gap-based threshold: {gap_based_threshold:.6f}")

    # Similar to compute_targets in recommender: estimate depth vs breadth ratio
    # We want fewer depth categories to ensure they dominate
    max_depth_cats = 4  # Maximum depth categories
    estimated_depth_count = min(max_depth_cats, max(1, num_categories // 2))  # Aim for roughly half or less
    estimated_breadth_count = max(0, num_categories - estimated_depth_count)

    # Calculate ratio similar to compute_targets: depth_count / (depth_count + breadth_count)
    total_estimated = estimated_depth_count + estimated_breadth_count
    if total_estimated > 0:
        depth_ratio = estimated_depth_count / total_estimated
    else:
        depth_ratio = 0.3  # Conservative default

    # Base threshold range (min and max)
    # These scale with total credits, but we want higher thresholds to be more selective
    if total_credits >= 200:
        min_threshold = 0.20
        max_threshold = 0.30
    elif total_credits >= 120:
        min_threshold = 0.15
        max_threshold = 0.25
    elif total_credits >= 60:
        min_threshold = 0.12
        max_threshold = 0.22
    elif total_credits >= 30:
        min_threshold = 0.10
        max_threshold = 0.20
    elif total_credits >= 15:
        min_threshold = 0.08
        max_threshold = 0.15
    else:
        min_threshold = 0.05
        max_threshold = 0.12

    # Dynamic threshold calculation: base + scale * (1 - depth_ratio)
    # When depth_ratio is lower (fewer depth categories), threshold should be higher (more selective)
    base = min_threshold
    scale = max_threshold - min_threshold
    # Invert the ratio: lower depth_ratio means higher threshold (more selective)
    dynamic_threshold = base + scale * (1 - depth_ratio * 0.7)  # 0.7 factor to moderate the effect
    dynamic_threshold = min(max(dynamic_threshold, min_threshold), max_threshold)

    # Apply dominance factor similar to compute_targets (dominance_factor = 1.5)
    # If there's a clear dominant category, increase threshold to ensure only it qualifies
    if len(sorted_percentages) > 1:
        second_percentage = sorted_percentages.iloc[1]
        # If the top category is significantly larger than the second, be more selective
        if max_percentage > 0.4 and max_percentage > second_percentage * 1.5:
            # Dominant category exists - increase threshold to exclude smaller ones
            dynamic_threshold = max(dynamic_threshold, second_percentage * 1.2)

    # Additional adjustment: if max percentage is very high, ensure threshold is high enough
    # to exclude significantly smaller categories
    if max_percentage > 0.5:
        # Very dominant category - threshold should be at least 40% of max to exclude others
        dynamic_threshold = max(dynamic_threshold, max_percentage * 0.4)

    # Bounds we try to enforce
    LOWER_BOUND = 0.02
    UPPER_BOUND = 0.50

    # Use gap-based threshold if available and reasonable, otherwise use computed dynamic threshold
    # Gap-based threshold takes priority as it represents a natural break in the data
    if gap_based_threshold is not None:
        candidate_threshold = max(LOWER_BOUND, min(UPPER_BOUND, gap_based_threshold))
        final_threshold = candidate_threshold
    else:
        if max_percentage < LOWER_BOUND:
            final_threshold = max(0.0, max_percentage)
        else:
            final_threshold = max(LOWER_BOUND, min(UPPER_BOUND, dynamic_threshold))
            if max_percentage < final_threshold:
                final_threshold = max_percentage * 0.999999

    if logger is not None:
        if gap_based_threshold is not None:
            logger.info(f"Dynamic threshold calculation: gap-based={gap_based_threshold:.6f}, "
                        f"computed={dynamic_threshold:.3f}, final={final_threshold:.6f}")
        else:
            logger.info(f"Dynamic threshold calculation: min_threshold={min_threshold:.3f}, "
                        f"max_threshold={max_threshold:.3f}, depth_ratio={depth_ratio:.3f}, "
                        f"max_percentage={max_percentage:.3f}, initial={dynamic_threshold:.3f}, final={final_threshold:.6f}")
    else:
        if gap_based_threshold is not None:
            print(f"Dynamic threshold calculation: gap-based={gap_based_threshold:.6f}, "
                  f"computed={dynamic_threshold:.3f}, final={final_threshold:.6f}")
        else:
            print(f"Dynamic threshold calculation: min_threshold={min_threshold:.3f}, "
                  f"max_threshold={max_threshold:.3f}, depth_ratio={depth_ratio:.3f}, "
                  f"max_percentage={max_percentage:.3f}, initial={dynamic_threshold:.3f}, final={final_threshold:.6f}")

    return final_threshold


def compute_tshape(df, min_percentage=None):
    """
    Compute T-shape metrics from categorized subjects.
    
    Calculates depth (specialization) and breadth (general knowledge) metrics
    based on category percentages. Uses a dynamic threshold if min_percentage
    is not provided.
    
    Args:
        df: DataFrame with columns 'Category' and 'Credits', containing
            categorized subjects
        min_percentage: Optional minimum percentage threshold for depth categories.
                       If None, a dynamic threshold is calculated based on the
                       distribution of credits across categories.
    
    Returns:
        tuple: (depth, breadth, depth_categories, breadth_categories, 
                category_percentages, threshold_used)
            - depth: Total credits in depth categories
            - breadth: Number of breadth categories
            - depth_categories: List of category names classified as depth
            - breadth_categories: List of category names classified as breadth
            - category_percentages: Series mapping category names to percentages
            - threshold_used: The percentage threshold used to determine depth
    
    Note:
        The 'Uncategorized' category is excluded from depth and breadth calculations.
        Up to 4 categories can be classified as depth categories.
    """
    total_credits = df['Credits'].sum()
    category_credits = df.groupby('Category')['Credits'].sum().sort_values(ascending=False)
    category_percentages = category_credits / total_credits

    # Exclude 'Uncategorized' when computing threshold
    filtered_category_credits = category_credits.drop("Uncategorized", errors="ignore")
    filtered_category_percentages = filtered_category_credits / total_credits
    num_categories = len(filtered_category_percentages)

    # Calculate dynamic threshold if not provided
    if min_percentage is None:
        min_percentage = calculate_dynamic_threshold(
            filtered_category_percentages, total_credits, num_categories,
            category_credits=filtered_category_credits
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