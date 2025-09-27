# This is the work of Dominika Rybarova: https://is.muni.cz/auth/th/er64i/?strpo=250

import re
import os
import PyPDF2
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import unicodedata
from transformers import pipeline
from functools import lru_cache

# --- CACHED CLASSIFIER ---
@lru_cache(maxsize=1)
def load_classifier():
    return pipeline("zero-shot-classification", model="valhalla/distilbart-mnli-12-1")

# --- Funkcie ---
def normalize_text(text):
    # Converts ligatures like ﬁ → fi, removes weird unicode spaces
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
    match = re.search(r"Name of study field\s*:?\s*(.+)", text)
    return match.group(1).strip() if match else "Unknown"

def extract_subjects(text):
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

def categorize_subjects(df):
    candidate_labels = ["Data Science", "Programming", "Management", "Ethics", "Geography"]
    classifier = load_classifier()

    keyword_map = {
        "Data Science": ["data", "statistics", "machine learning", "analysis", "ai"],
        "Programming": ["programming", "java", "software", "code", "python", "development"],
        "Management": ["management", "project", "business", "marketing"],
        "Ethics": ["ethics", "philosophy", "morality"],
        "Geography": ["map", "earth", "field", "geography"]
    }

    def keyword_fallback(text):
        text = text.lower()
        for category, keywords in keyword_map.items():
            if any(word in text for word in keywords):
                return category
        return "Uncategorized"

    def hybrid_classify(row):
        text = row['Subject'] + ". " + row['Description']
        result = classifier(text, candidate_labels)
        if result['scores'][0] >= 0.25:
            return result['labels'][0]
        else:
            return keyword_fallback(text)

    df['Category'] = df.apply(hybrid_classify, axis=1)
    return df

def compute_tshape(df, min_percentage=0.25):
    total_credits = df['Credits'].sum()
    category_credits = df.groupby('Category')['Credits'].sum().sort_values(ascending=False)
    category_percentages = category_credits / total_credits

    depth_categories = category_percentages[category_percentages >= min_percentage].index.tolist()
    depth = category_credits[depth_categories].sum()

    breadth_categories = [cat for cat in category_credits.index if cat not in depth_categories]
    breadth = len(breadth_categories)

    return depth, breadth, depth_categories, breadth_categories, category_percentages

def plot_tshape_single(ax, depth_categories, breadth_categories, category_colors):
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
    ax.set_title("T-Shape")
    ax.set_frame_on(False)

def plot_all_graphs(depth, breadth, depth_categories, breadth_categories, subjects_df, category_percentages):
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
    category_colors = {
        "Data Science": "red",
        "Programming": "blue",
        "Management": "orange",
        "Ethics": "purple",
        "Geography": "green",
        "Uncategorized": "gray"
    }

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
    ax2.set_title("Podiel kreditov podľa kategórií")
    ax2.axis('equal')

    ax3 = plt.subplot2grid((4, 2), (1, 1))
    # Calculate category credits from the dataframe
    category_credits = subjects_df.groupby('Category')['Credits'].sum()
    
    # Sort by credits
    sorted_categories = category_credits.sort_values()
    category_names = sorted_categories.index.tolist()
    credit_values = sorted_categories.values.tolist()
    
    ax3.barh(category_names, credit_values, color=[category_colors.get(cat, 'gray') for cat in category_names])
    ax3.set_title("Počet kreditov podľa kategórií")
    ax3.set_xlabel("Kredity")
    ax3.grid(axis='x', linestyle='--', alpha=0.6)

    # Small T-shape comparisons - Commented out since comparison files don't exist
    # Uncomment and provide valid file paths if you want comparison charts
    # small_fig, axs = plt.subplots(1, 3, figsize=(12, 3))
    # comparison_files = [
    #     "path/to/comparison1.pdf",
    #     "path/to/comparison2.pdf",
    #     "path/to/comparison3.pdf"
    # ]
    #
    # for i, (file_path, ax) in enumerate(zip(comparison_files, axs)):
    #     if os.path.exists(file_path):
    #         with open(file_path, "rb") as f:
    #         text = extract_text_from_pdf(f)
    #         df = extract_subjects(text)
    #         df = categorize_subjects(df)
    #         _, _, d_cat, b_cat, _ = compute_tshape(df)
    #         plot_tshape_single(ax, d_cat, b_cat, category_colors)
    #         ax.set_title(f"Student {i + 1}", fontsize=9)

    plt.tight_layout()
    # Save the plots to files since we're using non-interactive backend
    import os
    current_dir = os.getcwd()
    file_path = os.path.join(current_dir, 'tshape_analysis_main.png')
    plt.savefig(file_path, dpi=300, bbox_inches='tight')
    print(f"Main analysis plot saved as: {file_path}")
    print(f"Current working directory: {current_dir}")
    print(f"File exists: {os.path.exists(file_path)}")
    print(f"File size: {os.path.getsize(file_path) if os.path.exists(file_path) else 'N/A'} bytes")

def display_subjects_table(subjects_df, save_csv=True, csv_filename="subjects_table"):
    """Display subjects dataframe in a nice table format and optionally save as CSV."""
    print("\n" + "="*80)
    print("SUBJECTS CATEGORIZATION TABLE")
    print("="*80)
    
    # Create a nicely formatted table
    print(f"{'Subject':<20} {'Credits':<10} {'Category':<15}")
    print("-" * 50)
    
    for _, row in subjects_df.iterrows():
        subject = str(row['Subject'])[:18] + ".." if len(str(row['Subject'])) > 20 else str(row['Subject'])
        credits = str(row['Credits'])
        category = str(row['Category'])
        print(f"{subject:<20} {credits:<10} {category:<15}")
    
    print("-" * 50)
    print(f"Total subjects: {len(subjects_df)}")
    print(f"Total credits: {subjects_df['Credits'].sum()}")
    
    # Save as CSV if requested
    if save_csv:
        try:
            csv_path = f"{csv_filename}.csv"
            subjects_df.to_csv(csv_path, index=False)
            print(f"\nTable saved as CSV: {csv_path}")
        except Exception as e:
            print(f"Warning: Could not save CSV: {e}")
    
    return subjects_df

def analyze_syllabus(syllabus_path, save_plots=True, plot_filename="tshape_analysis", show_table=True, interactive_plots=False):
    """Analyze a syllabus and return T-shape results."""
    if interactive_plots:
        import matplotlib
        matplotlib.use('TkAgg')  # Use interactive backend for display
    else:
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend for saving
    
    text = normalize_text(extract_text_from_pdf(syllabus_path))
    study_field = extract_study_field(text)
    subjects_df = extract_subjects(text)
    subjects_df = categorize_subjects(subjects_df)
    
    # Debug: Check the dataframe
    print(f"Debug - DataFrame shape: {subjects_df.shape}")
    print(f"Debug - DataFrame columns: {subjects_df.columns.tolist()}")
    print(f"Debug - Sample subjects: {subjects_df.head().to_dict('records')}")
    
    depth, breadth, depth_categories, breadth_categories, category_percentages = compute_tshape(subjects_df)
    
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
        "subjects_df": subjects_df
    }

# Example usage
if __name__ == "__main__":
    try:
        results = analyze_syllabus("../sylaby_abs_predmetu_mjmeuvtt.pdf")
        print("Study field:", results["study_field"])
        print("Depth:", results["depth"])
        print("Breadth:", results["breadth"])
        print("Depth categories:", results["depth_categories"])
        print("Breadth categories:", results["breadth_categories"])

        print("\nAnalysis complete! Check the generated PNG files for visualizations and CSV for the subjects table.")
        print("\nTo see the T-shape plots interactively, use:")
        print("results = analyze_syllabus('sylaby_abs_predmetu_mjmeuvtt.pdf', interactive_plots=True)")
        
    except Exception as e:
        print(f"Error: {e}")