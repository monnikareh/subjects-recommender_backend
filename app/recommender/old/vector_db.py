import os
from dotenv import load_dotenv

import pickle
import numpy as np
import requests
from typing import List, Dict, Optional, Tuple

from openai import OpenAI

from app.logger_definition import logger

load_dotenv()

try:
    from app.recommender.embedder import cosine_similarity
except ImportError:
    
    def cosine_similarity(a, b):
        raise Exception("Cosine similarity functionality not available")


# Configure OpenAI client for CERIT-SC Chat AI
def get_openai_client():
    """Get OpenAI client configured for CERIT-SC Chat AI."""
    return OpenAI(
        base_url="https://chat.ai.e-infra.cz/api",
        api_key=os.getenv("E_INFRA_API_TOKEN"),
    )


def get_available_models():
    """
    Get available models from CERIT-SC Chat AI API.
    Returns a list of model names.
    """
    try:
        api_key = os.getenv("E_INFRA_API_TOKEN")
        if not api_key:
            logger.error("E_INFRA_API_TOKEN environment variable not set")
            return []

        headers = {"Authorization": f"Bearer {api_key}"}
        response = requests.get("https://chat.ai.e-infra.cz/api/models", headers=headers)
        response.raise_for_status()

        data = response.json()
        models = [model["id"] for model in data.get("data", [])]
        logger.info(f"Available models: {models}")
        return models

    except Exception as e:
        logger.error(f"Error fetching available models: {e}")
        return []


# Initialize OpenAI client with error handling
try:
    client = get_openai_client()
except Exception as e:
    print(f"Warning: OpenAI client initialization failed: {e}")
    print("Semantic similarity features will be disabled.")
    client = None

# Create embeddings from courses and student needs
def get_embedding(text, model="text-embedding-3-small"):
    if client is None:
        raise Exception("OpenAI client not initialized. Please set E_INFRA_API_TOKEN environment variable.")
    text = text.replace("\n", " ")
    return client.embeddings.create(input=[text], model=model).data[0].embedding

class CourseVectorDB:
    """
    Simple vector database for storing and retrieving course embeddings.
    Uses pickle for persistence and numpy for vector operations.
    """
    
    def __init__(self, db_path: str = "course_embeddings.pkl"):
        self.db_path = db_path
        self.embeddings: Dict[int, np.ndarray] = {}  # course_id -> embedding
        self.course_metadata: Dict[int, Dict] = {}  # course_id -> metadata
        self.load_db()
    
    def load_db(self):
        """Load embeddings from disk if they exist."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'rb') as f:
                    data = pickle.load(f)
                    self.embeddings = data.get('embeddings', {})
                    self.course_metadata = data.get('metadata', {})
                logger.info(f"Loaded {len(self.embeddings)} course embeddings from {self.db_path}")
            except Exception as e:
                logger.error(f"Error loading vector database: {e}")
                self.embeddings = {}
                self.course_metadata = {}
        else:
            logger.info("No existing vector database found, starting fresh")
    
    def save_db(self):
        """Save embeddings to disk."""
        try:
            data = {
                'embeddings': self.embeddings,
                'metadata': self.course_metadata
            }
            with open(self.db_path, 'wb') as f:
                pickle.dump(data, f)
            logger.info(f"Saved {len(self.embeddings)} course embeddings to {self.db_path}")
        except Exception as e:
            logger.error(f"Error saving vector database: {e}")

    def get_course_text(self, course) -> str:
        """Extract text content from course for embedding."""
        text_parts = []
        text_parts.append(course.course_name_en or course.course_name or "")
        text_parts.append(course.goals_en or course.goals or "")
        text_parts.append(course.outline_en or course.outline or "")
        text_parts.append(course.keywords or "")
        text_parts.append(course.learning_outcomes_en or course.learning_outcomes or "")
        text_parts.append(course.teaching_methods_en or course.teaching_methods or "")
        text_parts.append(course.evaluation_methods_en or course.evaluation_methods or "")
        text_parts.append(course.syllabus or "")
        text_parts.append(course.category or "")

        return "\n".join([p.strip() for p in text_parts if p and p.strip()])
    
    def get_or_compute_embedding(self, course) -> np.ndarray:
        """Get embedding for course, computing if not cached."""
        course_id = course.id
        
        if course_id in self.embeddings:
            return self.embeddings[course_id]
        
        # Compute new embedding
        course_text = self.get_course_text(course)
        if not course_text.strip():
            logger.warning(f"No text content found for course {course_id}")
            return np.zeros(1536)  # Default embedding size for text-embedding-3-small
        
        try:
            embedding = get_embedding(course_text)
            self.embeddings[course_id] = embedding
            self.course_metadata[course_id] = {
                'course_code': getattr(course, 'course_code', ''),
                'course_name': getattr(course, 'course_name', ''),
                'category': getattr(course, 'category', ''),
                'text_length': len(course_text)
            }
            logger.debug(f"Computed embedding for course {course_id}")
            return embedding
        except Exception as e:
            logger.error(f"Error computing embedding for course {course_id}: {e}")
            return np.zeros(1536)
    
    def compute_embeddings_for_courses(self, courses: List) -> Dict[int, np.ndarray]:
        """Compute embeddings for a list of courses."""
        embeddings = {}
        for course in courses:
            embeddings[course.id] = self.get_or_compute_embedding(course)
        return embeddings
    
    def get_similar_courses(self, target_embedding: np.ndarray, courses: List, 
                           top_k: int = 10) -> List[Tuple[object, float]]:
        """Find most similar courses to target embedding."""
        similarities = []
        
        for course in courses:
            course_embedding = self.get_or_compute_embedding(course)
            similarity = cosine_similarity(target_embedding, course_embedding)
            similarities.append((course, similarity))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def get_embedding_by_id(self, course_id: int) -> Optional[np.ndarray]:
        """Get embedding for specific course ID."""
        return self.embeddings.get(course_id)
    
    def clear_db(self):
        """Clear all embeddings from memory and disk."""
        self.embeddings = {}
        self.course_metadata = {}
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        logger.info("Vector database cleared")
    
    def get_stats(self) -> Dict:
        """Get database statistics."""
        return {
            'total_embeddings': len(self.embeddings),
            'db_size_mb': os.path.getsize(self.db_path) / (1024 * 1024) if os.path.exists(self.db_path) else 0,
            'avg_text_length': np.mean([meta.get('text_length', 0) for meta in self.course_metadata.values()]) if self.course_metadata else 0
        }


# Global vector database instance
vector_db = CourseVectorDB()
