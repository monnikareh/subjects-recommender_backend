import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import re
import sys
import os

from sqlalchemy import inspect

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.db.database import get_courses_from_database, update_courses_in_database, get_all_faculties
from app.db.models import Course
from app.logger_definition import logger

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import umap

def courses_to_dataframe(courses: List[Course]) -> pd.DataFrame:
    """
    Convert Course ORM objects to a Pandas DataFrame including all columns.

    Args:
        courses (List[Course]): List of Course ORM objects

    Returns:
        pd.DataFrame: DataFrame containing all course attributes
    """
    if not courses:
        logger.warning("No courses provided to convert.")
        return pd.DataFrame()

    # Get all column names from SQLAlchemy model
    mapper = inspect(Course)
    column_names = [column.key for column in mapper.columns]

    data = []
    for course in courses:
        row = {}
        for col in column_names:
            value = getattr(course, col)
            # replace None with empty string to avoid NaN if you prefer
            row[col] = value if value is not None else ""
        data.append(row)

    df = pd.DataFrame(data, columns=column_names)
    logger.info(f"Converted {len(courses)} courses to DataFrame with {len(column_names)} columns")
    return df

class BERTopicCategorizer:
    """
    This class provides BERTopic-based categorization for courses loaded from database:
    - Loads courses from database
    - Performs BERTopic categorization
    - Saves results back to database
    - Supports filtering by faculty, semester, etc.
    """
    
    def __init__(self, 
                 embedding_model: str = "all-MiniLM-L6-v2",
                 min_topic_size: int = 5,
                 n_topics: Optional[int] = None,
                 predefined_categories: Optional[List[str]] = None,
                 use_predefined: bool = False):
        """
        Initialize the database-integrated BERTopic categorizer.

        Args:
            embedding_model: Sentence transformer model to use
            min_topic_size: Minimum size of topics for automatic discovery
            n_topics: Number of topics (if using predefined categories)
            predefined_categories: List of predefined category names
            use_predefined: Whether to use predefined categories as guidance
        """
        self.embedding_model_name = embedding_model
        self.min_topic_size = min_topic_size
        self.predefined_categories = predefined_categories or self._get_default_categories()
        self.n_topics = len(self._get_default_categories()) if n_topics is None else n_topics
        self.use_predefined = use_predefined
        
        # Initialize components
        self.topic_model = None
        self.embedding_model = None
        self.topics = None
        self.probs = None
        self.topic_labels = {}
        
        self._initialize_models()
    
    def _get_default_categories(self) -> List[str]:
        """Get default predefined categories for computer science courses."""
        return [
            # Core CS / Theory
            "Algorithms & Theory & Logic",
            "Mathematics & Statistics",
            "Programming & Languages",

            # Software & Systems
            "Software Engineering",
            "Computer Systems & Architecture",
            "Operating Systems",
            "Networks & Security",

            # AI & Data
            "Machine Learning & AI",
            "Natural Language Processing",
            "Data Science & Big Data",
            "Database & Data Management",
            "Bioinformatics",

            # Graphics & Visualization
            "Computer Graphics & Visualization",
            "Game Development",
            "Human-Computer Interaction & Graphic Design",

            # Education & Society
            "Informatics in Education",
            "Information & Society",
            "Project Management",
            "Research & Academic",
        ]
    
    def _initialize_models(self):
        """Initialize BERTopic and embedding models."""
        umap_model = umap.UMAP(
            n_neighbors=30,
            n_components=5,
            min_dist=0.1,
            metric='cosine',
            random_state=42
        )
        try:
            # Initialize embedding model
            self.embedding_model = SentenceTransformer(self.embedding_model_name)

            if self.use_predefined and self.n_topics:
                # Use predefined categories with KMeans clustering
                cluster_model = KMeans(n_clusters=self.n_topics, random_state=42)
                self.topic_model = BERTopic(
                    embedding_model=self.embedding_model,
                    umap_model=umap_model,
                    hdbscan_model=cluster_model,
                    min_topic_size=self.min_topic_size,
                    verbose=True
                )
            else:
                # Use automatic topic discovery
                self.topic_model = BERTopic(
                    embedding_model=self.embedding_model,
                    umap_model=umap_model,
                    min_topic_size=self.min_topic_size,
                    verbose=True
                )
            
            logger.info(f"✓ Initialized BERTopic with {self.embedding_model_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize BERTopic with custom embedding: {e}")
            # Fallback to default BERTopic without custom embedding
            try:
                logger.info("Attempting fallback to default BERTopic configuration...")
                self.topic_model = BERTopic(
                    umap_model=umap_model,
                    min_topic_size=self.min_topic_size, 
                    verbose=True
                )
                self.embedding_model = None
                logger.info("✓ Fallback to default BERTopic configuration successful")
            except Exception as e2:
                logger.error(f"Failed to initialize default BERTopic: {e2}")
                # Try with minimal configuration
                try:
                    logger.info("Attempting minimal BERTopic configuration...")
                    self.topic_model = BERTopic(verbose=False)
                    self.embedding_model = None
                    logger.info("✓ Minimal BERTopic configuration successful")
                except Exception as e3:
                    logger.error(f"Failed to initialize minimal BERTopic: {e3}")
                    self.topic_model = None

    def preprocess_text(self, text: str) -> str:
        """Preprocess text for better BERTopic quality."""
        if not text or pd.isna(text):
            return ""
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove special characters but keep spaces and basic punctuation
        text = re.sub(r'[^\w\s\-\.]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def create_course_texts(self, courses_df: pd.DataFrame) -> List[str]:
        """Create text representations for courses from DataFrame."""
        texts = []
        
        for _, row in courses_df.iterrows():
            # Get English fields
            course_name = str(row.get('course_name_en', ''))
            if not course_name:
                course_name = str(row.get('course_name', ''))
            
            goals = str(row.get('goals_en', ''))
            outline = str(row.get('outline_en', ''))
            learning_outcomes = str(row.get('learning_outcomes_en', ''))
            prerequisites = str(row.get('prerequisites_text_en', ''))
            
            # Combine non-empty fields
            text_parts = []
            
            if course_name and course_name.strip():
                text_parts.append(course_name)
            
            if goals and goals.strip():
                text_parts.append(goals)
                
            if outline and outline.strip():
                text_parts.append(outline)
                
            if learning_outcomes and learning_outcomes.strip():
                text_parts.append(learning_outcomes)
            
            if prerequisites and prerequisites.strip():
                text_parts.append(prerequisites)
            
            # If we have any text, combine it
            if text_parts:
                combined_text = ". ".join(text_parts)
                processed_text = self.preprocess_text(combined_text)
                
                if processed_text:
                    texts.append(processed_text)
                else:
                    # Fallback to just course name
                    fallback_text = self.preprocess_text(course_name)
                    texts.append(fallback_text if fallback_text else "unknown course")
            else:
                # If no English fields available, use course name as fallback
                fallback_text = self.preprocess_text(course_name)
                texts.append(fallback_text if fallback_text else "unknown course")
        
        return texts
    
    def categorize_courses(self, courses: List[Course], manual_labels: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """
        Categorize courses directly from database using BERTopic.
        
        Args:
            courses: List of courses objects
            manual_labels: Optional dict mapping course codes to category names

        Returns:
            DataFrame with added 'Category', 'Topic_ID', and 'Confidence' columns
        """
        logger.info("Starting database-integrated BERTopic categorization")
        
        if self.topic_model is None:
            raise RuntimeError("BERTopic model not available")

        if not courses:
            logger.error("No courses found in database")
            return pd.DataFrame()
        
        # Change this to custom courses_to_dataframe that will work only with the rows I need?
        courses_df = courses_to_dataframe(courses)
        
        # Create text representations
        texts = self.create_course_texts(courses_df)
        logger.info(f"Created {len(texts)} course texts")

        self.topics, self.probs = self.topic_model.fit_transform(texts)

        # Get topic information
        topic_info = self.topic_model.get_topic_info()
        logger.info(f"Found {len(topic_info)} topics")
        
        # Map topics to categories
        self.topic_labels = self._map_topics_to_categories(topic_info)
        
        # Handle manual labels
        if manual_labels:
            logger.info(f"Applying {len(manual_labels)} manual labels")
            for i, (_, row) in enumerate(courses_df.iterrows()):
                course_code = row.get('course_code', '')
                if course_code in manual_labels:
                    # Override topic assignment for manually labeled courses
                    manual_category = manual_labels[course_code]
                    # Find or create topic for this manual category
                    topic_id = self._get_or_create_topic_for_category(manual_category)
                    self.topics[i] = topic_id
                    if self.probs is not None:
                        # Set high confidence for manual labels
                        if len(self.probs.shape) > 1:
                            self.probs[i] = np.zeros(self.probs.shape[1])
                            self.probs[i][topic_id] = 0.95
                        else:
                            self.probs[i] = 0.95
        
        # Add results to dataframe
        result_df = courses_df.copy()
        result_df['Topic_ID'] = self.topics
        result_df['Category'] = [self.topic_labels.get(topic, f"Topic {topic}") for topic in self.topics]
        
        if self.probs is not None and len(self.probs.shape) > 1:
            result_df['Confidence'] = np.max(self.probs, axis=1)
        elif self.probs is not None and len(self.probs.shape) == 1:
            result_df['Confidence'] = self.probs
        else:
            result_df['Confidence'] = 1.0
        
        logger.info(f"Database BERTopic categorization complete. Found {len(set(self.topics))} topics")
        return result_df
    
    def _map_topics_to_categories(self, topic_info: pd.DataFrame) -> Dict[int, str]:
        """Map discovered topics to predefined categories based on similarity."""
        if not self.use_predefined or not self.predefined_categories:
            # Create generic topic labels
            topic_labels = {}
            for _, row in topic_info.iterrows():
                topic_id = row['Topic']
                topic_name = row['Name']
                topic_labels[topic_id] = topic_name
            return topic_labels
        
        # Get topic words for each discovered topic
        topic_labels = {}
        category_embeddings = self._create_predefined_topic_embeddings()
        
        if category_embeddings is not None and self.embedding_model:
            for _, row in topic_info.iterrows():
                topic_id = row['Topic']
                topic_words = self.topic_model.get_topic(topic_id)
                
                if topic_words:
                    topic_text = " ".join([word for word, _ in topic_words[:10]])
                    topic_embedding = self.embedding_model.encode([topic_text], normalize_embeddings=True)
                    if isinstance(topic_embedding, np.ndarray) and topic_embedding.dtype != np.float32:
                        topic_embedding = topic_embedding.astype(np.float32)
                    elif hasattr(topic_embedding, 'numpy'):
                        topic_embedding = topic_embedding.cpu().numpy().astype(np.float32)

                    similarities_tensor = self.embedding_model.similarity_pairwise(topic_embedding, category_embeddings)
                    similarities = similarities_tensor.cpu().numpy() if hasattr(similarities_tensor, 'cpu') else np.array(similarities_tensor)
                    if similarities.ndim > 1:
                        similarities = similarities.flatten()
                    best_category_idx = np.argmax(similarities)
                    best_similarity = float(similarities[best_category_idx])
                    
                    if best_similarity > 0.3:
                        topic_labels[topic_id] = self.predefined_categories[best_category_idx]
                    else:
                        topic_labels[topic_id] = row['Name']
                else:
                    topic_labels[topic_id] = row['Name']
        else:
            for _, row in topic_info.iterrows():
                topic_labels[row['Topic']] = row['Name']
        
        return topic_labels
    
    def _create_predefined_topic_embeddings(self) -> np.ndarray:
        """Create embeddings for predefined categories to guide topic modeling."""
        if not self.predefined_categories:
            return None
        
        # Create representative text for each category
        category_texts = []
        for category in self.predefined_categories:
            # Create descriptive text for each category
            category_description = self._get_category_description(category)
            combined_text = f"{category}. {category_description}"
            category_texts.append(combined_text)
        
        # Generate embeddings for category texts
        if self.embedding_model:
            category_embeddings = self.embedding_model.encode(category_texts, normalize_embeddings=True)
            if isinstance(category_embeddings, np.ndarray) and category_embeddings.dtype != np.float32:
                category_embeddings = category_embeddings.astype(np.float32)
            elif hasattr(category_embeddings, 'numpy'):
                category_embeddings = category_embeddings.cpu().numpy().astype(np.float32)
            return category_embeddings
        else:
            return None

    def _get_category_description(self, category: str) -> str:
        """Get description for a category."""
        descriptions = {
            # Core CS / Theory
            "Algorithms & Theory & Logic": "Courses on algorithms, data structures, computational complexity, formal logic, and theoretical computer science.",
            "Mathematics & Statistics": "Mathematical foundations for computer science including calculus, linear algebra, probability, and statistics.",
            "Programming & Languages": "Courses on programming paradigms, languages such as Python, Java, C++, and principles of language design.",

            # Software & Systems
            "Software Engineering": "Software development methodologies, requirements engineering, testing, agile practices, and software architecture.",
            "Computer Systems & Architecture": "Computer hardware, processor design, system-level architecture, and low-level programming.",
            "Operating Systems": "Operating system principles including process management, memory management, concurrency, scheduling, and Linux/Unix systems.",
            "Networks & Security": "Computer networks, internet protocols, wireless communication, cybersecurity, cryptography, and system security.",

            # AI & Data
            "Machine Learning & AI": "Machine learning, artificial intelligence, deep learning, reinforcement learning, and data mining techniques.",
            "Natural Language Processing": "Text processing, speech recognition, machine translation, and language modeling.",
            "Data Science & Big Data": "Data analysis, big data frameworks, data visualization, and applied statistics.",
            "Database & Data Management": "Relational and non-relational databases, SQL, data modeling, and large-scale data management.",
            "Bioinformatics": "Computational biology, genomics, proteomics, and analysis of biological data.",

            # Graphics & Visualization
            "Computer Graphics & Visualization": "Rendering, visualization techniques, 3D modeling, image processing, and visual computing.",
            "Game Development": "Game design, interactive media, game engines such as Unity and Unreal, and simulation programming.",
            "Human-Computer Interaction & Graphic Design": "User interface design, usability, user experience, and interaction design.",

            # Education & Society
            "Informatics in Education": "Courses on teaching informatics, digital literacy, e-learning, and educational technology.",
            "Information & Society": "Ethics, privacy, digital divide, and the impact of information technology on society.",
            "Project Management": "Project planning, agile methods, risk management, teamwork, marketing, and service science.",
            "Research & Academic": "Research methodology, academic writing, scientific communication, and scholarly practices.",

            # Fallback
            "Other": "Courses that are interdisciplinary or do not fit into predefined categories."
        }
        return descriptions.get(category, "General course content in computer science")

    def _get_or_create_topic_for_category(self, category: str) -> int:
        """Get or create a topic ID for a manual category."""
        # Check if category already has a topic
        for topic_id, topic_label in self.topic_labels.items():
            if topic_label == category:
                return topic_id
        
        # Create new topic ID (use negative numbers for manual categories)
        new_topic_id = -(len(self.topic_labels) + 1)
        self.topic_labels[new_topic_id] = category
        return new_topic_id

    def add_categories_to_database(self, categorized_df):
        """
        Update the 'category' column in the Course table based on a categorized DataFrame.

        Args:
            categorized_df: DataFrame returned by BERTopicCategorizer.categorize_courses
                            Must contain columns 'course_code', 'faculty', 'semester', and 'Category'
        """
        if categorized_df.empty:
            logger.warning("No data to save to database")
            return

        # Convert DataFrame to list of dictionaries for database update
        courses_data = []
        
        for _, row in categorized_df.iterrows():
            # Ensure required fields are present
            if pd.isna(row.get('course_code')) or pd.isna(row.get('faculty')) or pd.isna(row.get('semester')):
                logger.warning(f"Skipping row with missing required fields: {row.get('course_code', 'N/A')}")
                continue
                
            course_data = {
                'course_code': str(row['course_code']),
                'faculty': str(row['faculty']),
                'semester': str(row['semester']),
                'category': str(row['Category']) if not pd.isna(row.get('Category')) else None
            }
            courses_data.append(course_data)
        
        if courses_data:
            logger.info(f"Updating {len(courses_data)} courses with category information")
            updated_count = update_courses_in_database(courses_data)
            logger.info(f"Successfully updated {updated_count} courses in database")
        else:
            logger.warning("No valid course data to update")
    
    def get_topic_info(self) -> pd.DataFrame:
        """Get detailed topic information."""
        if self.topic_model is None:
            return pd.DataFrame()
        
        topic_info = self.topic_model.get_topic_info()
        
        # Add custom labels
        topic_info['Custom_Label'] = topic_info['Topic'].map(self.topic_labels)
        
        return topic_info

def categorize_fi():
    from manual_labels_fi import manual_labels
    logger.info("PROCESSING FI FACULTY: Hybrid BERTopic - With Manual Labels")
    try:
        courses = get_courses_from_database('FI')
        if not courses:
            logger.warning(f"No courses found for faculty FI")

        logger.info(f"Found {len(courses)} courses for faculty FI")

        # Create hybrid BERTopic categorizer
        categorizer = BERTopicCategorizer(
            embedding_model="all-MiniLM-L6-v2",
            min_topic_size=2,
            use_predefined=True
        )

        result = categorizer.categorize_courses(
            courses=courses,
            manual_labels=manual_labels
        )

        if not result.empty:
            categorizer.add_categories_to_database(result)
        else:
            logger.warning(f"No results for faculty fi")

    except Exception as e:
        logger.error(f"Failed to process faculty fi: {e}")

def categorize_other_faculties():
    all_faculties = get_all_faculties()
    if not all_faculties:
        logger.error("No faculties found in database")
        return
    other_faculties = [f for f in all_faculties if f != 'FI']

    logger.info("PROCESSING NON-FI FACULTIES: Pure BERTopic - Automatic Topic Discovery")

    for faculty in other_faculties:
        logger.info(f"\n--- Processing faculty: {faculty} ---")

        try:
            # Get courses for this faculty
            courses = get_courses_from_database(faculty)
            if not courses:
                logger.warning(f"No courses found for faculty {faculty}")
                continue

            logger.info(f"Found {len(courses)} courses for faculty {faculty}")

            categorizer = BERTopicCategorizer(
                embedding_model="all-MiniLM-L6-v2",
                min_topic_size=2,
                use_predefined=False
            )
            result = categorizer.categorize_courses(courses)

            if not result.empty:
                categorizer.add_categories_to_database(result)
            else:
                logger.warning(f"No results for faculty {faculty}")

        except Exception as e:
            logger.error(f"Failed to process faculty {faculty}: {e}")

categorize_other_faculties()