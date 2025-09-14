# Database-integrated T-shape analysis
# This version fetches course categories from the database instead of using keyword-based categorization

import re
import os
import PyPDF2
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import unicodedata
import sys
from typing import List, Dict, Optional, Tuple
from functools import lru_cache

# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from app.subjects_update.db.database import get_courses_from_database, courses_to_dataframe
from app.subjects_update.db.models import Course
from app.logger_definition import logger

# --- CACHED DATABASE CONNECTION ---
@lru_cache(maxsize=1)
def get_database_courses():
    """Get all courses from database with categories."""
    try:
        courses = get_courses_from_database()
        logger.info(f"Loaded {len(courses)} courses from database")
        return courses
    except Exception as e:
        logger.error(f"Failed to load courses from database: {e}")
        return []

# --- FUNCTIONS ---
def normalize_text(text):
    """Converts ligatures like ﬁ → fi, removes weird unicode spaces"""
    text = unicodedata.normalize("NFKD", text)
    text = text.replace("\u00A0", " ")  # non-breaking space → normal space
    return text

def extract_text_from_pdf(file_path):
    """Extract text from PDF file path or file object."""
    text = ""
    try:
        if isinstance(file_path, str):
            # If it's a file path, open the file
            with open(file_path, "rb") as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    extracted_text = page.extract_text()
                    if extracted_text:
                        text += extracted_text + "\n"
        else:
            # If it's already a file object
            reader = PyPDF2.PdfReader(file_path)
            for page in reader.pages:
                extracted_text = page.extract_text()
                if extracted_text:
                    text += extracted_text + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
        raise
    return text

def extract_study_field(text):
    """Extract study field from PDF text."""
    match = re.search(r"Name of study field\s*:?\s*(.+)", text)
    return match.group(1).strip() if match else "Unknown"

def extract_subjects(text):
    """Extract subjects from PDF text."""
    marker = "Form of study"
    if marker in text:
        text = text.split(marker, 1)[1]
    lines = [line.strip() for line in text.split("\n") if not line.strip().startswith("•")]
    clean_text = "\n".join(lines)
    names = re.findall(r'\b[A-Z]+\d{2,}[A-Za-z0-9\s-]+', clean_text)
    subjects = re.findall(r'(?<=Course objectives).*?(?=Syllabus)', clean_text, re.DOTALL)
    credits_raw = re.findall(r'Number of credits:\s*(\d+)\s*credit', clean_text, re.IGNORECASE)

    min_length = min(len(names), len(subjects), len(credits_raw))
    names = names[:min_length]
    subjects = subjects[:min_length]
    credits = list(map(int, credits_raw[:min_length]))

    def clean_text(text):
        text = text.lower()
        noise_words = ["introduction", "practice", "systems", "science", "management", "course objectives"]
        for word in noise_words:
            text = text.replace(word, "")
        return text.strip()

    cleaned_subjects = [clean_text(desc) for desc in subjects]

    return pd.DataFrame({'Subject': names, 'Description': cleaned_subjects, 'Credits': credits})

def find_course_in_database(course_name: str, database_courses: List[Course]) -> Optional[Course]:
    """
    Find a course in the database by matching course names.
    
    Args:
        course_name: Course name from PDF (e.g., "IA011 Introduction to Algorithms")
        database_courses: List of Course objects from database
        
    Returns:
        Matching Course object or None if not found
    """
    # Extract course code from the name (e.g., "IA011" or "TI9006a" from "IA011 Introduction to Algorithms")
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
    depth_categories = filtered_category_percentages[
        filtered_category_percentages >= min_percentage
        ].index.tolist()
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


def plot_tshape_single(ax, depth_categories, breadth_categories, category_colors):
    """Plot a single T-shape visualization."""
    # Convert to native Python types to avoid numpy issues
    depth_categories = list(depth_categories)
    breadth_categories = list(breadth_categories)
    
    center_x = 0
    top_y = 0
    bar_width = 0.6
    bar_spacing = bar_width + 0.2

    for i, category in enumerate(depth_categories):
        color = category_colors.get(category, "gray")
        bottom_y = -i * bar_spacing
        ax.bar(center_x, -bar_spacing, color=color, width=0.5, bottom=bottom_y)

    for i, category in enumerate(breadth_categories):
        color = category_colors.get(category, "gray")
        ax.barh(top_y, 1, color=color, height=0.5, left=-len(breadth_categories) / 2 + i)

    ax.set_xlim(-len(breadth_categories), len(breadth_categories))
    ax.set_ylim(-bar_spacing * (len(depth_categories) + 1), 2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("T-Shape (Database Categories)")
    ax.set_frame_on(False)

def plot_all_graphs(depth, breadth, depth_categories, breadth_categories, subjects_df, category_percentages):
    """Create comprehensive T-shape visualization."""
    # Debug: Print what we're receiving
    print(f"DEBUG - plot_all_graphs received:")
    print(f"  depth: {depth} (type: {type(depth)})")
    print(f"  breadth: {breadth} (type: {type(breadth)})")
    print(f"  depth_categories: {depth_categories} (type: {type(depth_categories)})")
    print(f"  breadth_categories: {breadth_categories} (type: {type(breadth_categories)})")
    print(f"  subjects_df shape: {subjects_df.shape}")
    print(f"  category_percentages: {category_percentages} (type: {type(category_percentages)})")
    
    # Check if we have data to plot
    if len(depth_categories) == 0 and len(breadth_categories) == 0:
        print("WARNING: No categories to plot!")
        return
    
    if subjects_df.empty:
        print("WARNING: Empty subjects dataframe!")
        return
    
    fig = plt.figure(figsize=(16, 12))
    
    # Generate colors for categories dynamically
    unique_categories = list(set(depth_categories + breadth_categories))
    colors = plt.cm.Set3(range(len(unique_categories)))
    category_colors = {cat: colors[i] for i, cat in enumerate(unique_categories)}

    ax1 = plt.subplot2grid((4, 2), (0, 0), rowspan=2)
    plot_tshape_single(ax1, depth_categories, breadth_categories, category_colors)

    legend_elements = [mpatches.Patch(color=color, label=label) for label, color in category_colors.items()]
    ax1.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)

    ax2 = plt.subplot2grid((4, 2), (0, 1))
    # Handle both pandas Series and dictionary for plotting
    if hasattr(category_percentages, 'index'):
        # It's a pandas Series
        categories = category_percentages.index.tolist()
        percentages = category_percentages.values.tolist()
    else:
        # It's a dictionary
        categories = list(category_percentages.keys())
        percentages = list(category_percentages.values())
    
    colors = [category_colors.get(cat, 'gray') for cat in categories]
    
    ax2.pie(
        percentages,
        labels=categories,
        autopct='%1.1f%%',
        startangle=140,
        colors=colors
    )
    ax2.set_title("Podiel kreditov podľa kategórií (Database)")
    ax2.axis('equal')

    ax3 = plt.subplot2grid((4, 2), (1, 1))
    # Calculate category credits from the dataframe
    category_credits = subjects_df.groupby('Category')['Credits'].sum()
    
    # Sort by credits
    sorted_categories = category_credits.sort_values()
    category_names = sorted_categories.index.tolist()
    credit_values = sorted_categories.values.tolist()
    
    ax3.barh(category_names, credit_values, color=[category_colors.get(cat, 'gray') for cat in category_names])
    ax3.set_title("Počet kreditov podľa kategórií (Database)")
    ax3.set_xlabel("Kredity")
    ax3.grid(axis='x', linestyle='--', alpha=0.6)

    plt.tight_layout()
    # Save the plots to files since we're using non-interactive backend
    import os
    current_dir = os.getcwd()
    file_path = os.path.join(current_dir, 'tshape_analysis_database.png')
    plt.savefig(file_path, dpi=300, bbox_inches='tight')
    print(f"Database analysis plot saved as: {file_path}")
    print(f"Current working directory: {current_dir}")
    print(f"File exists: {os.path.exists(file_path)}")
    print(f"File size: {os.path.getsize(file_path) if os.path.exists(file_path) else 'N/A'} bytes")

def display_subjects_table(subjects_df, save_csv=True, csv_filename="subjects_table_database"):
    """Display subjects dataframe in a nice table format and optionally save as CSV."""
    print("\n" + "="*80)
    print("SUBJECTS CATEGORIZATION TABLE (Database-based)")
    print("="*80)
    
    # Create a nicely formatted table
    print(f"{'Subject':<20} {'Credits':<10} {'Category':<30} {'Matched Code':<15}")
    print("-" * 80)
    
    for _, row in subjects_df.iterrows():
        subject = str(row['Subject'])[:18] + ".." if len(str(row['Subject'])) > 20 else str(row['Subject'])
        credits = str(row['Credits'])
        category = str(row['Category'])[:28] + ".." if len(str(row['Category'])) > 30 else str(row['Category'])
        matched_code = str(row.get('Matched_Course_Code', ''))[:13] + ".." if len(str(row.get('Matched_Course_Code', ''))) > 15 else str(row.get('Matched_Course_Code', ''))
        print(f"{subject:<20} {credits:<10} {category:<30} {matched_code:<15}")
    
    print("-" * 80)
    print(f"Total subjects: {len(subjects_df)}")
    print(f"Total credits: {subjects_df['Credits'].sum()}")
    print(f"Matched subjects: {subjects_df['Matched_Course_Code'].notna().sum()}")
    print(f"Unmatched subjects: {subjects_df['Matched_Course_Code'].isna().sum()}")
    
    # Save as CSV if requested
    if save_csv:
        try:
            csv_path = f"{csv_filename}.csv"
            subjects_df.to_csv(csv_path, index=False)
            print(f"\nTable saved as CSV: {csv_path}")
        except Exception as e:
            print(f"Warning: Could not save CSV: {e}")
    
    return subjects_df

def analyze_syllabus_database(syllabus_path, 
                            faculty_filter: Optional[str] = None,
                            save_plots=True, 
                            plot_filename="tshape_analysis_database", 
                            show_table=True, 
                            interactive_plots=False):
    """
    Analyze a syllabus using database categories instead of keyword-based categorization.
    
    Args:
        syllabus_path: Path to the PDF syllabus file
        faculty_filter: Optional faculty filter for database courses (e.g., 'FI', 'FF')
        save_plots: Whether to save plots to files
        plot_filename: Base filename for saved plots
        show_table: Whether to display the subjects table
        interactive_plots: Whether to show plots interactively
        
    Returns:
        Dictionary with analysis results
    """
    if interactive_plots:
        import matplotlib
        matplotlib.use('TkAgg')  # Use interactive backend for display
    else:
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend for saving
    
    # Load courses from database
    logger.info("Loading courses from database...")
    database_courses = get_database_courses()
    
    if faculty_filter:
        database_courses = [c for c in database_courses if c.faculty == faculty_filter]
        logger.info(f"Filtered to {len(database_courses)} courses from faculty '{faculty_filter}'")

    if not database_courses:
        logger.error("No courses found in database")
        return {}
    
    # Extract text and subjects from PDF
    text = normalize_text(extract_text_from_pdf(syllabus_path))
    study_field = extract_study_field(text)
    subjects_df = extract_subjects(text)
    
    # Categorize subjects using database
    subjects_df = categorize_subjects_from_database(subjects_df, database_courses)
    
    # Debug: Check the dataframe
    print(f"Debug - DataFrame shape: {subjects_df.shape}")
    print(f"Debug - DataFrame columns: {subjects_df.columns.tolist()}")
    print(f"Debug - Sample subjects: {subjects_df.head().to_dict('records')}")
    
    depth, breadth, depth_categories, breadth_categories, category_percentages, min_percentage = compute_tshape(subjects_df)

    # Debug: Check T-shape results
    print(f"Debug - T-shape results:")
    print(f"  depth: {depth}")
    print(f"  breadth: {breadth}")
    print(f"  depth_categories: {depth_categories}")
    print(f"  breadth_categories: {breadth_categories}")
    print(f"  category_percentages: {category_percentages}")
    
    # Display subjects table if requested
    if show_table:
        display_subjects_table(subjects_df)
    
    # Handle plots
    if save_plots or interactive_plots:
        try:
            if interactive_plots:
                # Show plots interactively
                plot_all_graphs(depth, breadth, depth_categories, breadth_categories, subjects_df, category_percentages)
                plt.show()  # This will display the plots
                print("Plots displayed interactively. Close the plot windows to continue.")
            else:
                # Save plots to files
                plot_all_graphs(depth, breadth, depth_categories, breadth_categories, subjects_df, category_percentages)
                print(f"Plots saved as '{plot_filename}_main.png'")
        except Exception as e:
            print(f"Warning: Could not handle plots: {e}")
            import traceback
            traceback.print_exc()
    
    return {
        "study_field": study_field,
        "depth": depth,
        "breadth": breadth,
        "depth_categories": depth_categories,
        "breadth_categories": breadth_categories,
        "category_percentages": category_percentages,
        "subjects_df": subjects_df,
        "database_courses_used": len(database_courses),
        "matched_subjects": subjects_df['Matched_Course_Code'].notna().sum(),
        "unmatched_subjects": subjects_df['Matched_Course_Code'].isna().sum()
    }


# Example usage
if __name__ == "__main__":
    try:
        # Test with a sample PDF
        pdf_path = "sylaby_abs_predmetu_mjmeuvtt.pdf"

        if os.path.exists(pdf_path):
            results = analyze_syllabus_database(pdf_path)
            print("\n" + "=" * 60)
            print("DATABASE-BASED T-SHAPE ANALYSIS RESULTS")
            print("=" * 60)
            print(f"Study field: {results.get('study_field', 'Unknown')}")
            print(f"Depth: {results.get('depth', 0)}")
            print(f"Breadth: {results.get('breadth', 0)}")
            print(f"Depth categories: {results.get('depth_categories', [])}")
            print(f"Breadth categories: {results.get('breadth_categories', [])}")
            print(f"Database courses used: {results.get('database_courses_used', 0)}")
            print(f"Matched subjects: {results.get('matched_subjects', 0)}")
            print(f"Unmatched subjects: {results.get('unmatched_subjects', 0)}")

            print(
                "\nAnalysis complete! Check the generated PNG files for visualizations and CSV for the subjects table.")
            print("\nTo see the T-shape plots interactively, use:")
            print("results = analyze_syllabus_database('sylaby_abs_predmetu_mjmeuvtt.pdf', interactive_plots=True)")
        else:
            print(f"PDF file not found: {pdf_path}")
            print("Please provide a valid PDF path or place the PDF in the current directory.")

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()