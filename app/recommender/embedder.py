# -------------------------
# Embedding and Vector Database functionality
# -------------------------
from typing import List, Any, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.logger_definition import logger


class CourseEmbeddingManager:
    """Manages course embeddings and vector similarity search."""

    def __init__(self, embedding_model_name='paraphrase-multilingual-MiniLM-L12-v2', 
                 index_path='course_index.faiss', metadata_path='course_metadata.pkl'):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index = None
        self.course_ids = []
        self.course_texts = []
        self.embeddings = None
        
        # Try to load existing index
        self.load_index()

    def create_course_text(self, course) -> str:
        """Create a comprehensive text representation of a course."""
        text_parts = [
            course.course_name or "",
            course.course_name_en or "",
            course.outline or "",
            course.outline_en or "",
            course.goals or "",
            course.goals_en or "",
            course.keywords or "",
            course.learning_outcomes or "",
            course.learning_outcomes_en or "",
            course.prerequisites_text or "",
            course.prerequisites_text_en or "",
            course.evaluation_methods_en or "",
            course.evaluation_methods or "",
            course.teaching_methods_en or "",
            course.teaching_methods or "",
            course.syllabus or "",
            course.category or ""
        ]
        return " ".join(filter(None, text_parts))

    def build_embeddings_index(self, courses: List[Any]) -> None:
        """Build FAISS index for course embeddings."""
        logger.info(f"Building embeddings index for {len(courses)} courses")

        self.course_ids = []
        self.course_texts = []

        # Prepare course texts
        for course in courses:

            course_text = self.create_course_text(course)
            self.course_texts.append(course_text)
            self.course_ids.append(course.id)

        # Generate embeddings
        logger.info("Generating embeddings...")
        self.embeddings = self.embedding_model.encode(self.course_texts, show_progress_bar=True)

        # Build FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings)

        logger.info(f"Built FAISS index with {self.index.ntotal} vectors of dimension {dimension}")
        
        # Save index and metadata
        self.save_index()

    def search_similar_courses(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        """Search for courses similar to the query text."""
        if self.index is None:
            raise ValueError("Index not built. Call build_embeddings_index first.")

        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self.index.search(query_embedding, k)

        # Return course IDs and similarity scores
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.course_ids):  # Valid index
                results.append((self.course_ids[idx], float(score)))

        return results

    def get_course_embedding(self, course_id: int) -> Optional[np.ndarray]:
        """Get embedding for a specific course."""
        if self.index is None:
            return None

        try:
            idx = self.course_ids.index(course_id)
            return self.embeddings[idx]
        except ValueError:
            return None
    
    def save_index(self) -> None:
        """Save FAISS index and metadata to disk."""
        try:
            import os
            import pickle
            
            # Save FAISS index
            if self.index is not None:
                faiss.write_index(self.index, self.index_path)
                logger.info(f"Saved FAISS index to {self.index_path}")
            
            # Save metadata
            metadata = {
                'course_ids': self.course_ids,
                'course_texts': self.course_texts,
                'embeddings': self.embeddings,
                'dimension': self.embeddings.shape[1] if self.embeddings is not None else None
            }
            
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(metadata, f)
            logger.info(f"Saved metadata to {self.metadata_path}")
            
        except Exception as e:
            logger.error(f"Error saving index: {e}")
    
    def load_index(self) -> bool:
        """Load FAISS index and metadata from disk."""
        try:
            import os
            import pickle
            
            # Check if files exist
            if not (os.path.exists(self.index_path) and os.path.exists(self.metadata_path)):
                logger.info("No existing index found")
                return False
            
            # Load FAISS index
            self.index = faiss.read_index(self.index_path)
            logger.info(f"Loaded FAISS index from {self.index_path}")
            
            # Load metadata
            with open(self.metadata_path, 'rb') as f:
                metadata = pickle.load(f)
            
            self.course_ids = metadata['course_ids']
            self.course_texts = metadata['course_texts']
            self.embeddings = metadata['embeddings']
            
            logger.info(f"Loaded metadata: {len(self.course_ids)} courses, dimension {metadata['dimension']}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading index: {e}")
            return False
    
    def is_index_loaded(self) -> bool:
        """Check if index is loaded and ready."""
        return self.index is not None and len(self.course_ids) > 0


# Global embedding manager instance
_embedding_manager = None


def get_embedding_manager() -> CourseEmbeddingManager:
    """Get or create the global embedding manager."""
    global _embedding_manager
    if _embedding_manager is None:
        _embedding_manager = CourseEmbeddingManager()
    return _embedding_manager


def compute_semantic_similarity(course_text: str, interest_text: str, course_id: int = None) -> float:
    """Compute semantic similarity between course text and interest text.
    
    Args:
        course_text: The course text to compare
        interest_text: The interest/target text to compare against
        course_id: Optional course ID to check for pre-computed embeddings
    
    Returns:
        Cosine similarity score between 0 and 1
    """
    # Use the global embedding manager to avoid reloading the model
    embedding_manager = get_embedding_manager()

    # Check if we can use pre-computed course embedding
    course_embedding = None
    if (course_id is not None and 
        embedding_manager.is_index_loaded() and 
        course_id in embedding_manager.course_ids):
        course_embedding = embedding_manager.get_course_embedding(course_id)
    
    # Generate course embedding if not available from vector DB
    if course_embedding is None:
        course_embedding = embedding_manager.embedding_model.encode([course_text])
        # Normalize for cosine similarity
        faiss.normalize_L2(course_embedding)
        course_embedding = course_embedding[0]
    else:
        # Pre-computed embeddings are already normalized
        pass

    # Generate interest embedding (always computed on-the-fly)
    interest_embedding = embedding_manager.embedding_model.encode([interest_text])
    faiss.normalize_L2(interest_embedding)
    interest_embedding = interest_embedding[0]

    # Compute cosine similarity (both embeddings are normalized)
    similarity = float(np.dot(course_embedding, interest_embedding))

    return similarity


def compute_semantic_similarities_batch(course_texts: List[str], interest_texts: List[str]) -> List[List[float]]:
    """Compute semantic similarities between multiple course texts and interest texts in batch."""
    embedding_manager = get_embedding_manager()

    # Generate embeddings for all texts at once
    all_texts = course_texts + interest_texts
    all_embeddings = embedding_manager.embedding_model.encode(all_texts)

    # Split embeddings
    course_embeddings = all_embeddings[:len(course_texts)]
    interest_embeddings = all_embeddings[len(course_texts):]

    # Compute cosine similarities
    similarities = []
    for course_emb in course_embeddings:
        course_similarities = []
        for interest_emb in interest_embeddings:
            similarity = np.dot(course_emb, interest_emb) / (
                    np.linalg.norm(course_emb) * np.linalg.norm(interest_emb)
            )
            course_similarities.append(float(similarity))
        similarities.append(course_similarities)

    return similarities
