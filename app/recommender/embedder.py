# -------------------------
# Embedding and Vector Database functionality
# -------------------------
from typing import List, Any, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.logger_definition import logger


class CourseEmbeddingManager:
    """Manages course embeddings and vector similarity search with full caching and quality validation."""

    def __init__(self, embedding_model_name='paraphrase-multilingual-MiniLM-L12-v2', 
                 index_path='course_index.faiss', metadata_path='course_metadata.pkl'):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index = None
        self.course_ids = []
        self.course_texts = []
        self.embeddings = None
        self.cache_timestamp = None
        self.cache_version = "1.0"
        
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

    def build_embeddings_index(self, courses: List[Any], force_rebuild: bool = False) -> None:
        """Build FAISS index for course embeddings with quality validation."""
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

        # Quality validation
        if not self._validate_embeddings_quality():
            logger.warning("Embedding quality validation failed, regenerating...")
            self.embeddings = self.embedding_model.encode(self.course_texts, show_progress_bar=True)

        # Build FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings)

        logger.info(f"Built FAISS index with {self.index.ntotal} vectors of dimension {dimension}")
        
        # Update cache timestamp
        import time
        self.cache_timestamp = time.time()
        
        # Save index and metadata
        self.save_index()

    def _validate_embeddings_quality(self) -> bool:
        """Validate the quality of generated embeddings."""
        try:
            # Check for NaN or infinite values
            if np.any(np.isnan(self.embeddings)) or np.any(np.isinf(self.embeddings)):
                logger.error("Embeddings contain NaN or infinite values")
                return False
            
            # Check embedding norms (should be reasonable)
            norms = np.linalg.norm(self.embeddings, axis=1)
            if np.any(norms < 0.1) or np.any(norms > 10.0):
                logger.warning(f"Some embeddings have unusual norms: min={np.min(norms):.3f}, max={np.max(norms):.3f}")
                return False
            
            # Check embedding dimensions
            if self.embeddings.shape[1] != 384:  # Expected dimension for the model
                logger.error(f"Unexpected embedding dimension: {self.embeddings.shape[1]}")
                return False
            
            logger.info("Embedding quality validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Error during embedding quality validation: {e}")
            return False

    def is_cache_fresh(self, max_age_hours: int = 24) -> bool:
        """Check if the cache is fresh enough."""
        if self.cache_timestamp is None:
            return False
        
        import time
        age_hours = (time.time() - self.cache_timestamp) / 3600
        return age_hours < max_age_hours

    def should_rebuild_cache(self, courses: List[Any], max_age_hours: int = 24) -> bool:
        """Determine if cache should be rebuilt."""
        # Check if cache is too old
        if not self.is_cache_fresh(max_age_hours):
            logger.info(f"Cache is older than {max_age_hours} hours, rebuilding...")
            return True
        
        # Check if course count changed significantly
        if len(courses) != len(self.course_ids):
            logger.info(f"Course count changed ({len(courses)} vs {len(self.course_ids)}), rebuilding...")
            return True
        
        # Check if any course IDs changed
        current_ids = {course.id for course in courses}
        cached_ids = set(self.course_ids)
        if current_ids != cached_ids:
            logger.info("Course IDs changed, rebuilding...")
            return True
        
        return False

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
            
            # Save metadata with enhanced information
            metadata = {
                'course_ids': self.course_ids,
                'course_texts': self.course_texts,
                'embeddings': self.embeddings,
                'dimension': self.embeddings.shape[1] if self.embeddings is not None else None,
                'cache_timestamp': self.cache_timestamp,
                'cache_version': self.cache_version,
                'total_courses': len(self.course_ids)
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
            
            # Load enhanced metadata (with fallback for old caches)
            self.cache_timestamp = metadata.get('cache_timestamp', None)
            self.cache_version = metadata.get('cache_version', '0.0')
            total_courses = metadata.get('total_courses', len(self.course_ids))
            
            logger.info(f"Loaded metadata: {len(self.course_ids)} courses, dimension {metadata['dimension']}")
            logger.info(f"Cache timestamp: {self.cache_timestamp}, version: {self.cache_version}")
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


def initialize_cache_with_all_courses(courses: List[Any], force_rebuild: bool = False) -> None:
    """Initialize the embedding cache with all courses."""
    embedding_manager = get_embedding_manager()
    
    # Check if we should rebuild the cache
    if force_rebuild or embedding_manager.should_rebuild_cache(courses):
        logger.info("Building/rebuilding embedding cache for all courses...")
        embedding_manager.build_embeddings_index(courses, force_rebuild=force_rebuild)
    else:
        logger.info("Using existing fresh cache")
    
    logger.info(f"Cache ready with {len(embedding_manager.course_ids)} courses")


def compute_semantic_similarity(course_text: str, interest_text: str, course_id: int = None) -> float:
    """Compute semantic similarity between course text and interest text with smart caching.
    
    Args:
        course_text: The course text to compare
        interest_text: The interest/target text to compare against
        course_id: Optional course ID to check for pre-computed embeddings
    
    Returns:
        Cosine similarity score between 0 and 1
    """
    # Use the global embedding manager to avoid reloading the model
    embedding_manager = get_embedding_manager()

    # Try to use cached course embedding first (if available and valid)
    course_embedding = None
    if (course_id is not None and 
        embedding_manager.is_index_loaded() and 
        course_id in embedding_manager.course_ids):
        
        try:
            course_embedding = embedding_manager.get_course_embedding(course_id)
            logger.debug(f"Using cached embedding for course {course_id}")
        except Exception as e:
            logger.warning(f"Failed to get cached embedding for course {course_id}: {e}")
            course_embedding = None
    
    # Fallback to real-time computation if cached embedding not available
    if course_embedding is None:
        course_embedding = embedding_manager.embedding_model.encode([course_text])
        # Normalize for cosine similarity
        faiss.normalize_L2(course_embedding)
        course_embedding = course_embedding[0]
        logger.debug(f"Computed real-time embedding for course {course_id}")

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
