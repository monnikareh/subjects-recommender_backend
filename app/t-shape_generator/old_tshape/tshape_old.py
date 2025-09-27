# This is the work of Dominika Rybarova: https://is.muni.cz/auth/th/er64i/?strpo=250

import re
import os
import unicodedata

import PyPDF2
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st
from transformers import pipeline
from functools import lru_cache

# Streamlit setup
st.set_page_config(page_title="T-Shape Profil Študenta", layout="wide")

# --- CACHED CLASSIFIER ---
@lru_cache(maxsize=1)
def load_classifier():
    return pipeline("zero-shot-classification", model="valhalla/distilbart-mnli-12-1")

# --- Funkcie ---
def extract_text_from_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        extracted_text = page.extract_text()
        if extracted_text:
            text += extracted_text + "\n"
    return text

def extract_study_field(text):
    match = re.search(r"Name of study field\s*:?\s*(.+)", text)
    return match.group(1).strip() if match else "Unknown"

def extract_subjects(text):
    names = re.findall(r'\b[A-Z]+\d{2,}[A-Za-z0-9\s-]+', text)
    subjects = re.findall(r'(?<=Course objectives).*?(?=Syllabus)', text, re.DOTALL)
    credits_raw = re.findall(r'Number of credits:\s*(\d+)\s*credit', text, re.IGNORECASE)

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
    ax2.pie(
        category_percentages,
        labels=category_percentages.index,
        autopct='%1.1f%%',
        startangle=140,
        colors=[category_colors.get(cat, 'gray') for cat in category_percentages.index]
    )
    ax2.set_title("Podiel kreditov podľa kategórií")
    ax2.axis('equal')

    ax3 = plt.subplot2grid((4, 2), (1, 1))
    category_credits = subjects_df.groupby('Category')['Credits'].sum().sort_values()
    ax3.barh(category_credits.index, category_credits.values, color=[category_colors.get(cat, 'gray') for cat in category_credits.index])
    ax3.set_title("Počet kreditov podľa kategórií")
    ax3.set_xlabel("Kredity")
    ax3.grid(axis='x', linestyle='--', alpha=0.6)

    # Small T-shape comparisons
    small_fig, axs = plt.subplots(1, 3, figsize=(12, 3))
    comparison_files = [
        r"C:/Users/Domca99/Desktop/MUNI/tshape/testing_pdfs/01.pdf",
        r"C:/Users/Domca99/Desktop/MUNI/tshape/testing_pdfs/02.pdf",
        r"C:/Users/Domca99/Desktop/MUNI/tshape/testing_pdfs/03.pdf"
    ]

    for i, (file_path, ax) in enumerate(zip(comparison_files, axs)):
        if os.path.exists(file_path):
            with open(file_path, "rb") as f:
                text = extract_text_from_pdf(f)
                df = extract_subjects(text)
                df = categorize_subjects(df)
                _, _, d_cat, b_cat, _ = compute_tshape(df)
                plot_tshape_single(ax, d_cat, b_cat, category_colors)
                ax.set_title(f"Student {i + 1}", fontsize=9)

    plt.tight_layout()
    st.pyplot(fig)
    st.pyplot(small_fig)

def normalize_text(text):
    # Converts ligatures like ﬁ → fi, removes weird unicode spaces
    text = unicodedata.normalize("NFKD", text)
    text = text.replace("\u00A0", " ")  # non-breaking space → normal space
    return text

# --- Streamlit Rozhranie ---
st.title("\U0001F9E0 Student T-Shape Profile")
st.write("Upload your PDF file of passed courses and get your T-Shape analysis.")

uploaded_file = st.file_uploader("Choose PDF file", type=["pdf"])

if uploaded_file is not None:
    if st.button("Analyse"):
        with st.spinner('Processing...'):
            text = normalize_text(extract_text_from_pdf(uploaded_file))
            study_field = extract_study_field(text)
            subjects_df = extract_subjects(text)
            subjects_df = categorize_subjects(subjects_df)
            depth, breadth, depth_categories, breadth_categories, category_percentages = compute_tshape(subjects_df)

            st.success("Analysis done!")

            st.subheader("\U0001F4C4 Subject categorisation")
            st.dataframe(subjects_df[['Subject', 'Credits', 'Category']])

            st.subheader("\U0001F4CA Graphical analysis")
            plot_all_graphs(depth, breadth, depth_categories, breadth_categories, subjects_df, category_percentages)
