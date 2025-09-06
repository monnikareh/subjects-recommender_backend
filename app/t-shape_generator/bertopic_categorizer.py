import logger_definition

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import re
from collections import Counter
import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from subjects_update.db.database import courses_to_dataframe, get_courses_from_database
from subjects_update.db.models import Course

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import umap

logger = logger_definition.logger

class BERTopicCategorizer:
    """
    Database-integrated BERTopic course categorizer.
    
    This class provides BERTopic-based categorization with full database integration:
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
        self.n_topics = n_topics
        self.predefined_categories = predefined_categories or self._get_default_categories()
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
            "Machine Learning & AI",
            "Software Engineering", 
            "Algorithms & Programming",
            "Mathematics & Statistics",
            "Networks & Security",
            "Database & Data Management",
            "Computer Graphics & Visualization",
            "Operating Systems",
            "Computer Architecture",
            "Theory & Logic",
            "Research & Academic",
            "Information & Society",
            "Human-Computer Interaction",
            "Project Management",
            "Other"
        ]
    
    def _initialize_models(self):
        """Initialize BERTopic and embedding models."""
        try:
            # Initialize embedding model
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            
            # Configure UMAP for small datasets
            umap_model = umap.UMAP(
                n_neighbors=min(15, 5),  # Reduce for small datasets
                n_components=2,
                min_dist=0.0,
                metric='cosine',
                random_state=42
            )
            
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
                # Use minimal UMAP for small datasets
                umap_model = umap.UMAP(
                    n_neighbors=3,
                    n_components=2,
                    min_dist=0.0,
                    metric='cosine',
                    random_state=42
                )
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
    
    def categorize_courses(self, courses: list[Course], manual_labels: Optional[Dict[str, str]] = None, update_existing_topics: bool = False) -> pd.DataFrame:
        """
        Categorize courses directly from database using BERTopic.
        
        Args:
            courses: List of courses objects
            semester: Filter by specific semester
            limit: Limit number of courses
            manual_labels: Optional dict mapping course codes to category names
            update_existing_topics: Whether to update existing topic model
            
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
        
        # Fit and transform with BERTopic
        if update_existing_topics and self.topics is not None:
            # Update existing model with new data
            new_topics, new_probs = self.topic_model.transform(texts)
            self.topics = np.concatenate([self.topics, new_topics])
            if new_probs is not None:
                if self.probs is not None:
                    self.probs = np.vstack([self.probs, new_probs])
                else:
                    self.probs = new_probs
        else:
            # Fit new model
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
                    # Create text representation of topic
                    topic_text = " ".join([word for word, _ in topic_words[:10]])
                    topic_embedding = self.embedding_model.encode([topic_text])
                    
                    # Calculate similarity with predefined categories
                    similarities = cosine_similarity(topic_embedding, category_embeddings)[0]
                    best_category_idx = np.argmax(similarities)
                    best_similarity = similarities[best_category_idx]
                    
                    # Use predefined category if similarity is high enough
                    if best_similarity > 0.3:
                        topic_labels[topic_id] = self.predefined_categories[best_category_idx]
                    else:
                        topic_labels[topic_id] = row['Name']
                else:
                    topic_labels[topic_id] = row['Name']
        else:
            # Fallback to original topic names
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
            category_embeddings = self.embedding_model.encode(category_texts)
            return category_embeddings
        else:
            return None
    
    def _get_category_description(self, category: str) -> str:
        """Get description for a category."""
        descriptions = {
            "Machine Learning & AI": "Courses covering machine learning, artificial intelligence, neural networks, and data mining",
            "Software Engineering": "Courses on software development, programming practices, and software design",
            "Algorithms & Programming": "Courses on algorithms, data structures, and programming languages",
            "Mathematics & Statistics": "Mathematical and statistical courses including calculus, algebra, and probability",
            "Networks & Security": "Courses on computer networks, cybersecurity, and protocols",
            "Database & Data Management": "Courses on database design, SQL, and data management",
            "Computer Graphics & Visualization": "Courses on graphics, visualization, and image processing",
            "Operating Systems": "Courses on operating system concepts and system programming",
            "Computer Architecture": "Courses on hardware design and computer system architecture",
            "Theory & Logic": "Theoretical computer science and formal methods",
            "Research & Academic": "Research-oriented courses and academic skills",
            "Information & Society": "Courses on the social impact of technology and ethics",
            "Human-Computer Interaction": "Courses on user interface design and human-computer interaction",
            "Project Management": "Courses on project planning, scheduling, risk management, and team collaboration",
            "Other": "Courses that don't fit into the above categories"
        }
        return descriptions.get(category, "General course content")
    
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
    '''
    def save_results_to_database(self, categorized_df: pd.DataFrame, 
                                update_existing: bool = True) -> bool:
        """
        Save categorization results back to the database.
        
        Args:
            categorized_df: DataFrame with categorization results
            update_existing: Whether to update existing course records
            
        Returns:
            True if successful, False otherwise
        """
        db = SessionLocal()
        try:
            updated_count = 0
            
            for _, row in categorized_df.iterrows():
                course_id = row['id']
                category = row['Category']
                topic_id = row['Topic_ID']
                confidence = row['Confidence']
                
                # Find the course in database
                course = db.query(Course).filter(Course.id == course_id).first()
                
                if course:
                    # Update course with categorization results
                    # Note: You might need to add these fields to your Course model
                    # For now, we'll use existing fields or add them as needed
                    
                    # You can add new fields to the Course model like:
                    # course.topic_category = category
                    # course.topic_id = topic_id
                    # course.topic_confidence = confidence
                    
                    # For demonstration, we'll use existing fields
                    # You might want to add these fields to your Course model:
                    # - topic_category (String)
                    # - topic_id (Integer) 
                    # - topic_confidence (Float)
                    
                    updated_count += 1
            
            db.commit()
            logger.info(f"✓ Updated {updated_count} courses in database with categorization results")
            return True
            
        except Exception as e:
            logger.error(f"Error saving results to database: {e}")
            db.rollback()
            return False
        finally:
            db.close()
    '''
    
    def get_topic_info(self) -> pd.DataFrame:
        """Get detailed topic information."""
        if self.topic_model is None:
            return pd.DataFrame()
        
        topic_info = self.topic_model.get_topic_info()
        
        # Add custom labels
        topic_info['Custom_Label'] = topic_info['Topic'].map(self.topic_labels)
        
        return topic_info
    
    def get_topic_words(self, topic_id: int, n_words: int = 10) -> List[tuple]:
        """Get representative words for a topic."""
        if self.topic_model is None:
            return []
        
        try:
            return self.topic_model.get_topic(topic_id)[:n_words]
        except:
            return []
    
    def get_topic_documents(self, topic_id: int, n_docs: int = 5) -> List[str]:
        """Get representative documents for a topic."""
        if self.topic_model is None or self.topics is None:
            return []
        
        try:
            return self.topic_model.get_representative_docs(topic_id)[:n_docs]
        except:
            return []
    
    def get_category_distribution(self) -> pd.DataFrame:
        """Get distribution of courses across categories."""
        if self.topics is None:
            return pd.DataFrame()
        
        # Count topics
        topic_counts = Counter(self.topics)
        
        # Create distribution dataframe
        distribution = []
        for topic_id, count in topic_counts.items():
            category = self.topic_labels.get(topic_id, f"Topic {topic_id}")
            distribution.append({
                'Topic_ID': topic_id,
                'Category': category,
                'Count': count,
                'Percentage': (count / len(self.topics)) * 100
            })
        
        return pd.DataFrame(distribution).sort_values('Count', ascending=False)
    
    def visualize_topics(self, save_path: Optional[str] = None, **kwargs):
        """Create topic visualization."""
        if self.topic_model is None:
            logger.error("No model available")
            return
        
        try:
            fig = self.topic_model.visualize_topics(**kwargs)
            if save_path:
                fig.write_html(save_path)
                logger.info(f"Visualization saved to {save_path}")
            else:
                fig.show()
        except Exception as e:
            logger.error(f"Visualization failed: {e}")
    
    def save_model(self, path: str):
        """Save the trained model and additional data."""
        if self.topic_model is None:
            logger.error("No model to save")
            return
        
        try:
            self.topic_model.save(path)
            
            import pickle
            additional_data = {
                'topics': self.topics,
                'probs': self.probs,
                'topic_labels': self.topic_labels,
                'predefined_categories': self.predefined_categories,
                'use_predefined': self.use_predefined
            }
            
            with open(f"{path}_additional.pkl", 'wb') as f:
                pickle.dump(additional_data, f)
            
            logger.info(f"Model and additional data saved to {path}")
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
    
    def load_model(self, path: str):
        """Load a trained model and additional data."""
        try:
            # Load BERTopic model
            self.topic_model = BERTopic.load(path)
            
            # Load additional data
            import pickle
            with open(f"{path}_additional.pkl", 'rb') as f:
                additional_data = pickle.load(f)
            
            self.topics = additional_data.get('topics')
            self.probs = additional_data.get('probs')
            self.topic_labels = additional_data.get('topic_labels', {})
            self.predefined_categories = additional_data.get('predefined_categories', [])
            self.use_predefined = additional_data.get('use_predefined', False)
            
            logger.info(f"Model and additional data loaded from {path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.topic_model = None


def main():
    """Main function demonstrating database-integrated BERTopic categorization."""

    logger.info("=== Database-Integrated BERTopic Categorization Demo ===")

    # Example 1: Pure BERTopic with database data
    logger.info("\n" + "=" * 60)
    logger.info("EXAMPLE 1: Pure BERTopic - Automatic Topic Discovery from Database")
    logger.info("=" * 60)

    courses = get_courses_from_database('FI')
    # Convert to DataFrame
    data = []
    for course in courses:
        data.append({
            'course_code': course.course_code,
            'course_name_en': course.course_name_en or course.course_name,
            'goals_en': course.goals_en or '',
            'outline_en': course.outline_en or '',
            'learning_outcomes_en': course.learning_outcomes_en or '',
        })

    courses_df = pd.DataFrame(data)

    try:
        # Initialize categorizer
        categorizer1 = BERTopicCategorizer(
            embedding_model="all-MiniLM-L6-v2",
            min_topic_size=3,
            use_predefined=False
        )

        result1 = categorizer1.categorize_courses(courses)

        if result1.empty:
            logger.error("No courses found or categorization failed")
            return

        print(f"\nPure BERTopic Results ({len(result1)} courses):")
        print("=" * 50)

        # Show topic distribution
        distribution1 = categorizer1.get_category_distribution()
        print("\nTopic Distribution:")
        for _, row in distribution1.iterrows():
            print(f"  {row['Category']}: {row['Count']} courses ({row['Percentage']:.1f}%)")

        # Show sample courses from each topic
        print(f"\nSample Courses by Topic:")
        for category in result1['Category'].unique():
            topic_courses = result1[result1['Category'] == category]
            print(f"\n{category} ({len(topic_courses)} courses):")
            for _, course in topic_courses.head(3).iterrows():
                name = course.get('course_name_en', 'Unknown')
                code = course.get('course_code', 'Unknown')
                confidence = course.get('Confidence', 0)
                print(f"  - {code}: {name} (confidence: {confidence:.3f})")

    except Exception as e:
        logger.error(f"Example 1 failed: {e}")
        import traceback
        traceback.print_exc()

    # Example 2: Guided BERTopic with predefined categories
    logger.info("\n" + "=" * 60)
    logger.info("EXAMPLE 2: Guided BERTopic - With Predefined Categories")
    logger.info("=" * 60)

    try:
        predefined_categories = [
            "Machine Learning & AI",
            "Software Engineering",
            "Algorithms & Programming",
            "Mathematics & Statistics",
            "Networks & Security",
            "Database & Data Management",
            "Computer Graphics & Visualization",
            "Computer Architecture",
            "Theory & Logic",
            "Research & Academic",
            "Information & Society",
            "Project Management",
            "Other"
        ]

        categorizer2 = BERTopicCategorizer(
            embedding_model="all-MiniLM-L6-v2",
            min_topic_size=2,
            n_topics=len(predefined_categories),
            predefined_categories=predefined_categories,
            use_predefined=True
        )

        # Categorize courses with predefined categories
        result2 = categorizer2.categorize_courses(courses=courses)

        if not result2.empty:
            print(f"\nGuided BERTopic Results ({len(result2)} courses):")
            print("=" * 50)

            # Show category distribution
            distribution2 = categorizer2.get_category_distribution()
            print("\nCategory Distribution:")
            for _, row in distribution2.iterrows():
                print(f"  {row['Category']}: {row['Count']} courses ({row['Percentage']:.1f}%)")

            # Show sample courses from each category
            print(f"\nSample Courses by Category:")
            for category in result2['Category'].unique():
                topic_courses = result2[result2['Category'] == category]
                print(f"\n{category} ({len(topic_courses)} courses):")
                for _, course in topic_courses.head(2).iterrows():
                    name = course.get('course_name_en', 'Unknown')
                    code = course.get('course_code', 'Unknown')
                    confidence = course.get('Confidence', 0)
                    print(f"  - {code}: {name} (confidence: {confidence:.3f})")

    except Exception as e:
        logger.error(f"Example 2 failed: {e}")
        import traceback
        traceback.print_exc()

    # Example 4: Hybrid approach with manual labels
    logger.info("\n" + "=" * 60)
    logger.info("EXAMPLE 4: Hybrid Approach - With Manual Labels")
    logger.info("=" * 60)

    try:
        manual_labels = {
            "CORE012": "Information & Society",  # Information Society
            "CORE024": "Information & Society",  # Ethics and Information Technology
            "IA011": "Algorithms & Programming",  # Programming Language Semantics
            "IA014": "Algorithms & Programming",  # Advanced Functional Programming
            "PA165": "Algorithms & Programming",
            "IB031": "Machine Learning & AI",  # Introduction to Machine Learning
            "IA176": "Machine Learning & AI",  # Safe and Explainable AI
            "MA009": "Mathematics & Statistics",  # Algebra II
            "MB141": "Mathematics & Statistics",  # Linear Algebra and Discrete Mathematics
            "IB002": "Algorithms & Programming",  # Algorithms and Data Structures I
            "IB005": "Theory & Logic",  # Formal Languages and Automata
            "IA174": "Networks & Security",  # Fundaments of Cryptography
            "IV126": "Machine Learning & AI",  # Fundamentals of Artificial Intelligence
            "PA179": "Project Management",
            "PA182": "Project Management",
            "PA187": "Project Management",
            "PB007": "Software Engineering",
            "PB009": "Computer Graphics & Visualization",
            "VV032": "Computer Graphics & Visualization",
            "VV050": "Computer Graphics & Visualization",
            "PA036": "Database & Data Management",
            "PA152": "Database & Data Management",
            "PV175": "Software Engineering",
            "PV004": "Software Engineering",
            "PV173": "Research & Academic",

            "IB015": "Algorithms & Programming",  # Non-Imperative Programming
            "IB016": "Algorithms & Programming",  # Seminar on Functional Programming
            "IB111": "Algorithms & Programming",  # Foundations of Programming
            "IB113": "Algorithms & Programming",  # Introduction to Programming and Algorithms
            "IB114": "Algorithms & Programming",  # Introduction to Programming and Algorithms II
            "IV003": "Algorithms & Programming",  # Algorithms and Data Structures II


            "IB030": "Machine Learning & AI",  # Introduction to Natural Language Processing
            "IV161": "Machine Learning & AI",  # Natural Language Processing in Practice


            "MA010": "Mathematics & Statistics",  # Graph Theory
            "MA012": "Mathematics & Statistics",  # Statistics II
            "MA015": "Mathematics & Statistics",  # Graph Algorithms
            "MA017": "Mathematics & Statistics",  # Geometric Algorithms
            "MA018": "Mathematics & Statistics",  # Numerical Methods
            "MB142": "Mathematics & Statistics",  # Applied Math Analysis
            "MB143": "Mathematics & Statistics",  # Design and Analysis of Statistical Experiments
            "MB151": "Mathematics & Statistics",  # Linear Models
            "MB152": "Mathematics & Statistics",  # Differential and Integral Calculus
            "MB153": "Mathematics & Statistics",  # Statistics I
            "MB154": "Mathematics & Statistics",  # Discrete Mathematics
            "MV008": "Mathematics & Statistics",  # Algebra I
            "MV013": "Mathematics & Statistics",  # Statistics for Computer Science

            # Theory & Logic courses
            "IA005": "Theory & Logic",  # Formal Languages and Automata
            "IA006": "Theory & Logic",  # Selected Topics on Automata Theory
            "IA008": "Theory & Logic",  # Computational Logic
            "IA012": "Theory & Logic",  # Complexity
            "IA038": "Theory & Logic",  # Types and Proofs
            "IA081": "Theory & Logic",  # Lambda Calculus
            "IA085": "Theory & Logic",  # Satisfiability and Automated Reasoning
            "IA101": "Theory & Logic",  # Algorithmics for Hard Problems
            "IA159": "Theory & Logic",  # Formal Methods for Software Analysis
            "IA168": "Theory & Logic",  # Algorithmic Game Theory
            "IA169": "Theory & Logic",  # Model Checking
            "IB107": "Theory & Logic",  # Computability and Complexity
            "MA007": "Theory & Logic",  # Mathematical Logic
            "IV029": "Theory & Logic",  # Introduction to Transparent Intensional Logic

            # Networks & Security courses
            "CORE146": "Networks & Security",  # Foundations of Computer Security and Authentication

            # Research & Academic courses
            "DACSE": "Research & Academic",  # Academic Communication Skills in English
            "DINDIV": "Research & Academic",  # Individual Research Plan of a Doctoral Student
            "DINKOL": "Research & Academic",  # Informatics Colloquium
            "DODIS": "Research & Academic",  # Dissertation Defense
            "DSZK": "Research & Academic",  # State Doctorate Exam
            "DTEDI": "Research & Academic",  # Preparation of Thesis Proposal
            "DUCIT": "Research & Academic",  # Teaching Lab
            "DUVOD": "Research & Academic",  # Introduction to PhD Study
            "DZAST": "Research & Academic",  # Internship Abroad
            "IA067": "Research & Academic",  # Informatics Colloquium

            # Software Engineering courses
            "IB109": "Software Engineering",  # Design and Implementation of Parallel Systems
            "IV074": "Software Engineering",  # Lab Project – ParaDiSe
            "IV115": "Software Engineering",  # Lab Seminar – ParaDiSe
            "IV125": "Software Engineering",  # Lab Seminar – Formela
            "IV127": "Software Engineering",  # Lab Project – Adaptive Learning
            "IV129": "Software Engineering",  # Lab Project – Sybila
            "IV131": "Software Engineering",  # Lab Seminar – Discrete Methods and Algorithms
            "IV132": "Software Engineering",  # Lab Seminar – LiVe
            "IV133": "Software Engineering",  # Lab Seminar – RationAI

            # Other courses (orientation, administrative, etc.)
            "Naskoc00": "Other",  # Přivítání na FI
            "Naskoc01": "Other",  # Erasmus a další možnosti studia v zahraničí
            "Naskoc02": "Other",  # S čím může pomoci studijní oddělení
            "Naskoc03": "Other",  # Seznámení s počítačovými učebnami a ISem
            "Naskoc04": "Other",  # Středisko Teiresiás – pomoc při studiu
            "Naskoc05": "Other",  # Představení spolků, senátu a dalších aktivit
            "Naskoc06": "Other",  # První zkouška na FI nanečisto
            "Naskoc07": "Other",  # Teambuilding
            "Naskoc09": "Other",  # Neformální setkání s garantem programu
            "Naskoc10": "Other",  # Zásady bezpečnosti s univerzitním expertem
        }

        if manual_labels:
            result4 = categorizer2.categorize_courses(
                courses=courses,
                manual_labels=manual_labels
            )

            if not result4.empty:
                print(f"\nHybrid Approach Results ({len(result4)} courses):")
                print("=" * 50)

                # Show results with manual labels
                print(f"\nCourses with Manual Labels:")
                for _, course in result4.iterrows():
                    code = course.get('course_code', 'Unknown')
                    if code in manual_labels:
                        name = course.get('course_name_en', 'Unknown')
                        category = course.get('Category', 'Unknown')
                        confidence = course.get('Confidence', 0)
                        print(f"  - {code}: {name} -> {category} (confidence: {confidence:.3f}) [MANUAL]")
        else:
            print("\nNo manual labels defined. Add course codes to manual_labels dict to test this feature.")

    except Exception as e:
        logger.error(f"Example 4 failed: {e}")
        import traceback
        traceback.print_exc()

    # Save results and model
    logger.info("\n" + "=" * 60)
    logger.info("SAVING RESULTS AND MODEL")
    logger.info("=" * 60)

    try:
        if 'result2' in locals() and not result2.empty:
            # Save results to CSV
            output_file = "database_bertopic_results.csv"
            result2.to_csv(output_file, index=False)
            logger.info(f"✓ Results saved to {output_file}")

            # Save model
            categorizer2.save_model("database_bertopic_model")
            logger.info("✓ Model saved to database_bertopic_model")

            # Create visualization
            try:
                categorizer2.visualize_topics(save_path="database_bertopic_visualization.html")
                logger.info("✓ Visualization saved to database_bertopic_visualization.html")
            except Exception as e:
                logger.warning(f"Could not create visualization: {e}")

            # Show topic information
            topic_info = categorizer2.get_topic_info()
            if not topic_info.empty:
                print(f"\nTopic Information:")
                print(topic_info[['Topic', 'Count', 'Name', 'Custom_Label']].to_string(index=False))

            # Show topic words for some topics
            print(f"\nTopic Keywords (first 3 topics):")
            for _, topic_row in topic_info.head(3).iterrows():
                topic_id = topic_row['Topic']
                topic_name = topic_row['Name']
                topic_words = categorizer2.get_topic_words(topic_id, n_words=5)

                print(f"\nTopic {topic_id} ({topic_name}):")
                for word, score in topic_words:
                    print(f"  {word}: {score:.3f}")

    except Exception as e:
        logger.error(f"Error saving results: {e}")

    logger.info("\n" + "=" * 60)
    logger.info("DEMO COMPLETE")
    logger.info("=" * 60)

    print(f"\n🎉 Database BERTopic categorization demo complete!")
    print(f"📊 Generated files:")
    print(f"  - database_bertopic_results.csv")
    print(f"  - database_bertopic_model (model files)")
    print(f"  - database_bertopic_visualization.html")

    # Show final statistics
    if 'result2' in locals() and not result2.empty:
        avg_confidence = result2['Confidence'].mean()
        print(f"📈 Average topic confidence: {avg_confidence:.3f}")
        print(f"📚 Total courses categorized: {len(result2)}")
        print(f"🏷️  Categories found: {result2['Category'].nunique()}")

if __name__ == "__main__":
    main()