import os
import json
import time
import hashlib
import pickle
from collections import defaultdict
import logging
from pathlib import Path
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

import pulp
import requests
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import faiss

from logger_definition import logger
from subjects_update.db.database import get_courses_from_database

# Cache configuration
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

def get_cache_key(courses, depth_cats, breadth_cats, model_name):
    """Generate a cache key for the given parameters."""
    # Create a hash of the relevant course data and parameters
    course_data = []
    for course in courses:
        course_data.append(f"{course.id}:{course.course_name}:{course.outline}:{course.goals}:{course.learning_outcomes}")
    
    content = f"{sorted(course_data)}:{depth_cats}:{breadth_cats}:{model_name}"
    return hashlib.md5(content.encode()).hexdigest()

def load_from_cache(cache_key):
    """Load weights from cache if available."""
    cache_file = CACHE_DIR / f"weights_{cache_key}.pkl"
    if cache_file.exists():
        try:
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
    return None

def save_to_cache(cache_key, weights):
    """Save weights to cache."""
    cache_file = CACHE_DIR / f"weights_{cache_key}.pkl"
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(weights, f)
        logger.info(f"Cached weights for {len(weights)} courses")
    except Exception as e:
        logger.warning(f"Failed to save cache: {e}")

# Configure Gemini client
def get_gemini_client():
    """Get Gemini client configured for free API."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set")
    
    genai.configure(api_key=api_key)
    return genai.GenerativeModel('gemini-1.5-flash')

# Initialize embedding model
def get_embedding_model():
    """Get the sentence transformer model for embeddings."""
    return SentenceTransformer('all-MiniLM-L6-v2')

def get_recommended_model():
    """
    Get the recommended Gemini model.
    """
    return "gemini-1.5-flash"

def get_course_weights_llm_batch(courses, depth_cats, breadth_cats, model_name="gemini-1.5-flash", batch_size=10, use_cache=True):
    """
    Ask LLM to assign relevance weights for multiple courses in batches.
    Much more efficient than individual requests. Uses caching for even better performance.
    """
    # Check cache first
    if use_cache:
        cache_key = get_cache_key(courses, depth_cats, breadth_cats, model_name)
        cached_weights = load_from_cache(cache_key)
        if cached_weights is not None:
            logger.info(f"Using cached weights for {len(courses)} courses")
            return cached_weights
        else:
            logger.info(f"No cache found, will compute weights for {len(courses)} courses")
    
    all_weights = {}
    
    # Process courses in batches
    for i in range(0, len(courses), batch_size):
        batch = courses[i:i + batch_size]
        
        # Create batch prompt
        courses_info = []
        for j, course in enumerate(batch):
            courses_info.append(f"""
Course {j+1}:
- ID: {course.id}
- Name: {course.course_name}
- Outline: {course.outline}
- Goals: {course.goals}
- Learning Outcomes: {course.learning_outcomes}
- Credits: {course.credits}
""")
        
        prompt = f"""
You are helping with course recommendation.
The student wants to focus on these categories:
Depth: {depth_cats}
Breadth: {breadth_cats}

Courses to analyze:
{chr(10).join(courses_info)}

Task:
For each course, assign how relevant it is to each category on a scale 0–1.
Output strictly in JSON like:
{{
    "course_1": {{"depth": {{"Category1": 0.7, "Category2": 0.2}}, "breadth": {{"CategoryX": 0.5}}}},
    "course_2": {{"depth": {{"Category1": 0.3, "Category2": 0.8}}, "breadth": {{"CategoryY": 0.2}}}},
    ...
}}
"""

        try:
            # Use Gemini client
            client = get_gemini_client()
            
            response = client.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.2,
                )
            )
            
            content = response.text

            try:
                # Clean up the response - remove markdown code blocks if present
                cleaned_content = content.strip()
                if cleaned_content.startswith('```json'):
                    cleaned_content = cleaned_content[7:]  # Remove ```json
                if cleaned_content.endswith('```'):
                    cleaned_content = cleaned_content[:-3]  # Remove ```
                cleaned_content = cleaned_content.strip()
                
                batch_weights = json.loads(cleaned_content)
                
                # Map back to course IDs
                for j, course in enumerate(batch):
                    course_key = f"course_{j+1}"
                    if course_key in batch_weights:
                        all_weights[course.id] = batch_weights[course_key]
                    else:
                        all_weights[course.id] = {"depth": {}, "breadth": {}}
                        
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse JSON response for batch {i//batch_size + 1}: {e}")
                # Assign empty weights for this batch
                for course in batch:
                    all_weights[course.id] = {"depth": {}, "breadth": {}}
                
        except Exception as e:
            logger.error(f"Error calling LLM API for batch {i//batch_size + 1}: {e}")
            # Assign empty weights for this batch
            for course in batch:
                all_weights[course.id] = {"depth": {}, "breadth": {}}

    # Save to cache for future use
    if use_cache and all_weights:
        logger.info(f"Saving {len(all_weights)} weights to cache with key: {cache_key[:8]}...")
        save_to_cache(cache_key, all_weights)

    return all_weights

def get_course_weights_llm(course, depth_cats, breadth_cats, model_name="gemini-1.5-flash"):
    """
    Legacy function for single course - kept for compatibility.
    """
    return get_course_weights_llm_batch([course], depth_cats, breadth_cats, model_name, 1)[course.id]


# -------------------------
# Embedding and Vector Database functionality
# -------------------------

class CourseEmbeddingManager:
    """Manages course embeddings and vector similarity search."""
    
    def __init__(self, embedding_model_name='all-MiniLM-L6-v2'):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.index = None
        self.course_ids = []
        self.course_texts = []
        self.embeddings = None
        
    def create_course_text(self, course) -> str:
        """Create a comprehensive text representation of a course."""
        text_parts = [
            course.course_name or "",
            course.course_name_en or "",
            course.outline or "",
            course.outline_en or "",
            course.goals or "",
            course.goals_en or "",
            course.learning_outcomes or "",
            course.learning_outcomes_en or "",
            course.prerequisites_text or "",
            course.prerequisites_text_en or "",
            course.notes or "",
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

# Global embedding manager instance
_embedding_manager = None

def get_embedding_manager() -> CourseEmbeddingManager:
    """Get or create the global embedding manager."""
    global _embedding_manager
    if _embedding_manager is None:
        _embedding_manager = CourseEmbeddingManager()
    return _embedding_manager

def compute_semantic_similarity(course_text: str, interest_text: str) -> float:
    """Compute semantic similarity between course text and interest text."""
    # Use the global embedding manager to avoid reloading the model
    embedding_manager = get_embedding_manager()
    
    # Generate embeddings
    course_embedding = embedding_manager.embedding_model.encode([course_text])
    interest_embedding = embedding_manager.embedding_model.encode([interest_text])
    
    # Compute cosine similarity
    similarity = np.dot(course_embedding[0], interest_embedding[0]) / (
        np.linalg.norm(course_embedding[0]) * np.linalg.norm(interest_embedding[0])
    )
    
    return float(similarity)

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

# -------------------------
# Prereq graph helpers (same as yours)
# -------------------------
def build_prereq_graph(courses):
    graph = defaultdict(list)
    for c in courses:
        if c.prerequisites:
            try:
                prereq_ids = {p.strip() for p in c.prerequisites.split(",")}
            except Exception:
                prereq_ids = set()
            for prereq in prereq_ids:
                graph[c.course_code].append(prereq)
    return graph

def get_all_prereqs(course_code, graph, visited=None):
    if visited is None:
        visited = set()
    if course_code not in graph:
        return set()
    for prereq in graph[course_code]:
        if prereq not in visited:
            visited.add(prereq)
            visited |= get_all_prereqs(prereq, graph, visited)
    return visited

# -------------------------
# Hybrid Scoring & filter function (uses LLM weights + semantic similarity)
# -------------------------

def filter_and_score_courses_hybrid(
    courses,
    current_credits,
    depth_targets,
    breadth_targets,
    study_type=None,
    fields_of_study=None,
    completed_courses=None,
    model_name="gemini-1.5-flash",
    batch_size=10,
    use_cache=True,
    fast_mode=False,
    semantic_interests=None,
    alpha=0.7,  # Weight for T-shape score
    beta=0.3,  # Weight for semantic similarity
    custom_categories=None,
    enhanced_categories=None  # New parameter for enhanced existing categories
):
    """
    Hybrid filter and score courses using both T-shape scoring and semantic similarity.
    
    Args:
        semantic_interests: List of interest strings for semantic matching
        alpha: Weight for T-shape score (0-1)
        beta: Weight for semantic similarity (0-1), should sum to 1 with alpha
        custom_categories: Dict of custom category names to interest descriptions
        enhanced_categories: Dict of existing category names to additional context descriptions
                            e.g., {"Business": "entrepreneurship, startups, management, marketing"}
    """
    if completed_courses is None:
        completed_courses = set()
    
    if semantic_interests is None:
        semantic_interests = []
    
    if custom_categories is None:
        custom_categories = {}
    
    if enhanced_categories is None:
        enhanced_categories = {}
    
    desired_targets = {**depth_targets, **breadth_targets}
    
    # Add custom categories to targets
    for cat_name, interest_desc in custom_categories.items():
        desired_targets[cat_name] = 1.0  # Default weight for custom categories
    
    # Filter courses first
    offered_courses = [c for c in courses if c.is_offered == "Ano"]
    
    if fast_mode:
        # Fast mode: only process top 50 most relevant courses by name matching
        logger.info(f"Fast mode: Processing top 50 courses out of {len(offered_courses)}")
        target_keywords = list(depth_targets.keys()) + list(breadth_targets.keys()) + list(custom_categories.keys()) + list(enhanced_categories.keys())
        
        # Simple keyword matching for fast filtering
        scored_courses = []
        for course in offered_courses:
            score = 0
            course_text = f"{course.course_name} {course.outline} {course.goals} {course.learning_outcomes}".lower()
            for keyword in target_keywords:
                if keyword.lower() in course_text:
                    score += 1
            scored_courses.append((score, course))
        
        # Sort by relevance and take top 50
        scored_courses.sort(key=lambda x: x[0], reverse=True)
        offered_courses = [course for _, course in scored_courses[:50]]
        logger.info(f"Fast mode: Selected {len(offered_courses)} most relevant courses")
    
    logger.info(f"Processing {len(offered_courses)} offered courses in batches of {batch_size}")
    
    # Get LLM weights for all courses in batches
    llm_weights = get_course_weights_llm_batch(
        offered_courses, depth_targets, breadth_targets, model_name, batch_size, use_cache
    )
    
    # Build embeddings index for semantic similarity
    embedding_manager = get_embedding_manager()
    embedding_manager.build_embeddings_index(offered_courses)
    
    # Pre-compute all course texts and interest texts for batch processing
    course_texts = [embedding_manager.create_course_text(c) for c in offered_courses]
    
    # Collect all unique interest texts
    all_interest_texts = []
    if semantic_interests:
        all_interest_texts.extend(semantic_interests)
    if custom_categories:
        all_interest_texts.extend(custom_categories.values())
    if enhanced_categories:
        all_interest_texts.extend(enhanced_categories.values())
    
    # Remove duplicates while preserving order
    unique_interest_texts = list(dict.fromkeys(all_interest_texts))
    
    # Compute all similarities in batch if we have interest texts
    if unique_interest_texts:
        logger.info(f"Computing semantic similarities for {len(offered_courses)} courses and {len(unique_interest_texts)} interest texts")
        batch_similarities = compute_semantic_similarities_batch(course_texts, unique_interest_texts)
        
        # Create mapping from interest text to index
        interest_to_idx = {text: idx for idx, text in enumerate(unique_interest_texts)}
    else:
        batch_similarities = None
        interest_to_idx = {}

    # Now score courses using hybrid approach
    filtered_courses = []
    score_map = {}
    semantic_scores = {}

    for i, c in enumerate(offered_courses):
        # T-shape score (existing logic)
        tshape_score = 0
        weights = llm_weights.get(c.id, {"depth": {}, "breadth": {}})
        
        # Depth categories
        for cat, w in weights.get("depth", {}).items():
            need = max(0, desired_targets.get(cat, 0) - current_credits.get(cat, 0))
            tshape_score += w * min(c.credits or 0, need)

        # Breadth categories
        for cat, w in weights.get("breadth", {}).items():
            need = max(0, desired_targets.get(cat, 0) - current_credits.get(cat, 0))
            tshape_score += w * min(c.credits or 0, need)
        
        # Custom categories (semantic matching)
        custom_score = 0
        if custom_categories and batch_similarities is not None:
            for cat_name, interest_desc in custom_categories.items():
                if interest_desc in interest_to_idx:
                    similarity = batch_similarities[i][interest_to_idx[interest_desc]]
                    need = max(0, desired_targets.get(cat_name, 0) - current_credits.get(cat_name, 0))
                    custom_score += similarity * min(c.credits or 0, need)
        
        # Enhanced categories (semantic matching for existing categories)
        enhanced_score = 0
        if enhanced_categories and batch_similarities is not None:
            for cat_name, additional_context in enhanced_categories.items():
                # Only apply if this category is in our targets
                if cat_name in desired_targets and additional_context in interest_to_idx:
                    similarity = batch_similarities[i][interest_to_idx[additional_context]]
                    need = max(0, desired_targets.get(cat_name, 0) - current_credits.get(cat_name, 0))
                    enhanced_score += similarity * min(c.credits or 0, need)
        
        # Semantic similarity score
        semantic_score = 0
        if semantic_interests and batch_similarities is not None:
            for interest in semantic_interests:
                if interest in interest_to_idx:
                    similarity = batch_similarities[i][interest_to_idx[interest]]
                    semantic_score += similarity
        
        # Normalize semantic score
        if semantic_interests:
            semantic_score = semantic_score / len(semantic_interests)
        
        # Hybrid score
        hybrid_score = alpha * (tshape_score + custom_score + enhanced_score) + beta * semantic_score
        
        # Optionally add study_type / fields_of_study bonuses
        if study_type and c.study_type and study_type.lower() in c.study_type.lower():
            hybrid_score += 0.5
        if fields_of_study and c.fields_of_study:
            if set(fields_of_study) & {s.strip() for s in c.fields_of_study.split(",")}:
                hybrid_score += 0.5

        if hybrid_score > 0:
            score_map[c.id] = hybrid_score
            semantic_scores[c.id] = {
                'tshape_score': tshape_score,
                'custom_score': custom_score,
                'enhanced_score': enhanced_score,
                'semantic_score': semantic_score,
                'hybrid_score': hybrid_score
            }
            filtered_courses.append(c)

    return filtered_courses, score_map, llm_weights, semantic_scores

# -------------------------
# Legacy Scoring & filter function (uses LLM weights only)
# -------------------------
def filter_and_score_courses_llm(
    courses,
    current_credits,
    depth_targets,
    breadth_targets,
    study_type=None,
    fields_of_study=None,
    completed_courses=None,
    model_name="deepseek-r1:latest",
    batch_size=10,
    use_cache=True,
    fast_mode=False
):
    """
    Filter and score courses, but use LLM to estimate category relevance.
    Now uses batch processing and caching for much better efficiency.
    
    Args:
        fast_mode: If True, only process top 50 courses by name similarity for instant results
    """
    if completed_courses is None:
        completed_courses = set()

    desired_targets = {**depth_targets, **breadth_targets}
    
    # Filter courses first
    offered_courses = [c for c in courses if c.is_offered == "Ano"]
    
    if fast_mode:
        # Fast mode: only process top 50 most relevant courses by name matching
        logger.info(f"Fast mode: Processing top 50 courses out of {len(offered_courses)}")
        target_keywords = list(depth_targets.keys()) + list(breadth_targets.keys())
        
        # Simple keyword matching for fast filtering
        scored_courses = []
        for course in offered_courses:
            score = 0
            course_text = f"{course.course_name} {course.outline}".lower()
            for keyword in target_keywords:
                if keyword.lower() in course_text:
                    score += 1
            scored_courses.append((score, course))
        
        # Sort by relevance and take top 50
        scored_courses.sort(key=lambda x: x[0], reverse=True)
        offered_courses = [course for _, course in scored_courses[:50]]
        logger.info(f"Fast mode: Selected {len(offered_courses)} most relevant courses")
    
    logger.info(f"Processing {len(offered_courses)} offered courses in batches of {batch_size}")
    
    # Get LLM weights for all courses in batches
    llm_weights = get_course_weights_llm_batch(
        offered_courses, depth_targets, breadth_targets, model_name, batch_size, use_cache
    )
    
    # Now score courses using the pre-computed weights
    filtered_courses = []
    score_map = {}

    for c in offered_courses:
        weights = llm_weights.get(c.id, {"depth": {}, "breadth": {}})

        score = 0
        # Depth categories
        for cat, w in weights.get("depth", {}).items():
            need = max(0, desired_targets.get(cat, 0) - current_credits.get(cat, 0))
            score += w * min(c.credits or 0, need)

        # Breadth categories
        for cat, w in weights.get("breadth", {}).items():
            need = max(0, desired_targets.get(cat, 0) - current_credits.get(cat, 0))
            score += w * min(c.credits or 0, need)

        # Optionally add study_type / fields_of_study bonuses
        if study_type and c.study_type and study_type.lower() in c.study_type.lower():
            score += 0.5
        if fields_of_study and c.fields_of_study:
            if set(fields_of_study) & {s.strip() for s in c.fields_of_study.split(",")}:
                score += 0.5

        if score > 0:
            score_map[c.id] = score
            filtered_courses.append(c)

    return filtered_courses, score_map, llm_weights


# -------------------------
# Main knapsack entry
# -------------------------
def tshape_knapsack_with_llm(current_credits,
                             depth_targets, breadth_targets,
                             max_credits=30,
                             study_type=None, fields_of_study=None, completed_courses=None,
                             alpha=1.0, beta=1.0, gamma=1.0, delta=1.0, epsilon=0.1, zeta=0.1,
                             faculty="FI", model_name=None, batch_size=10, use_cache=True, fast_mode=False,
                             semantic_interests=None, custom_categories=None, enhanced_categories=None, 
                             hybrid_alpha=0.7, hybrid_beta=0.3):
    """
    Main orchestrator with hybrid approach:
      - loads courses from DB
      - computes LLM soft-weights for each course w.r.t. requested categories
      - computes semantic similarity scores for custom interests
      - filters & scores courses using hybrid approach
      - builds knapsack with prerequisite chain constraints
      - solves and returns chosen courses
    """

    completed_courses = completed_courses or set()
    # combine categories and preserve ranking (depth first then breadth)
    target_order = list(depth_targets.keys()) + list(breadth_targets.keys())

    # Get recommended model if not specified
    if model_name is None:
        model_name = get_recommended_model()
        logger.info(f"Using model: {model_name}")

    courses = get_courses_from_database(faculty=faculty)

    # Use hybrid filtering and scoring
    weights = {"alpha":alpha, "beta":beta, "gamma":gamma, "delta":delta, "epsilon":epsilon, "zeta":zeta}
    filtered_courses, scores, llm_weights, semantic_scores = filter_and_score_courses_hybrid(
        courses,
        current_credits,
        depth_targets,
        breadth_targets,
        study_type=study_type,
        fields_of_study=fields_of_study,
        completed_courses=completed_courses,
        model_name=model_name,
        batch_size=batch_size,
        use_cache=use_cache,
        fast_mode=fast_mode,
        semantic_interests=semantic_interests,
        custom_categories=custom_categories,
        enhanced_categories=enhanced_categories,
        alpha=hybrid_alpha,
        beta=hybrid_beta
    )

    # Build pulp problem
    prob = pulp.LpProblem("tshape_llm_knapsack", pulp.LpMaximize)
    x = {c.id: pulp.LpVariable(f"x_{c.id}", cat="Binary") for c in filtered_courses}

    # Objective
    prob += pulp.lpSum(scores[c.id] * x[c.id] for c in filtered_courses)

    # Credit budget
    prob += pulp.lpSum((c.credits or 0) * x[c.id] for c in filtered_courses) <= max_credits

    # Prerequisite constraints
    graph = build_prereq_graph(filtered_courses)
    added_constraints = []
    for c in filtered_courses:
        if not getattr(c, "prerequisites", None):
            continue
        all_prereqs = get_all_prereqs(c.course_code, graph)
        for prereq_code in all_prereqs:
            if prereq_code in completed_courses:
                continue
            prereq_course = next((pc for pc in filtered_courses if pc.course_code == prereq_code), None)
            if prereq_course:
                # require: if choose course then choose its prereq (or must have completed)
                prob += x[c.id] <= x[prereq_course.id]
                added_constraints.append((c.course_code, prereq_code))

    if added_constraints:
        logger.info(f"Added {len(added_constraints)} prerequisite constraints")
    else:
        logger.info("No prerequisite constraints added")

    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    chosen = [c for c in filtered_courses if pulp.value(x[c.id]) == 1]
    # return chosen and debug info
    return {
        "chosen_courses": chosen,
        "score_map": scores,
        "llm_weights": llm_weights,
        "semantic_scores": semantic_scores,
        "filtered_count": len(filtered_courses),
        "total_candidates": len(courses)
    }

def tshape_knapsack_fast(current_credits, depth_targets, breadth_targets, **kwargs):
    """
    Fast version of the recommender that returns results in seconds.
    Uses caching and processes only the most relevant courses.
    """
    return tshape_knapsack_with_llm(
        current_credits=current_credits,
        depth_targets=depth_targets,
        breadth_targets=breadth_targets,
        fast_mode=True,
        use_cache=True,
        batch_size=5,  # Smaller batches for faster processing
        **kwargs
    )

def tshape_knapsack_hybrid(current_credits, depth_targets, breadth_targets, 
                          semantic_interests=None, custom_categories=None, enhanced_categories=None, **kwargs):
    """
    Hybrid recommender that combines T-shape scoring with semantic similarity.
    
    Args:
        current_credits: Current credits per category
        depth_targets: Depth category targets
        breadth_targets: Breadth category targets
        semantic_interests: List of interest strings for semantic matching
        custom_categories: Dict of custom category names to interest descriptions
        enhanced_categories: Dict of existing category names to additional context descriptions
        **kwargs: Additional arguments passed to main function
    """
    return tshape_knapsack_with_llm(
        current_credits=current_credits,
        depth_targets=depth_targets,
        breadth_targets=breadth_targets,
        semantic_interests=semantic_interests,
        custom_categories=custom_categories,
        enhanced_categories=enhanced_categories,
        **kwargs
    )

# -------------------------
# Example usage (not executed automatically)
# -------------------------
if __name__ == "__main__":
    # Example input
    depth_list = [("AI", 12), ("Security", 8)]
    breadth_list = [("Business", 3), ("Design", 3)]

    depth_targets = dict(depth_list)
    breadth_targets = dict(breadth_list)
    current_credits = {cat: 0 for cat in list(depth_targets.keys()) + list(breadth_targets.keys())}

    # Example with hybrid approach
    semantic_interests = [
        "I want to learn more about probabilistic machine learning",
        "I'm interested in computer vision and image processing"
    ]
    
    custom_categories = {
        "Programming_C": "programming in C language, systems programming, low-level programming",
        "Data_Visualization": "data visualization, charts, graphs, interactive dashboards"
    }
    
    # Enhanced categories - add more context to existing categories
    enhanced_categories = {
        "Business": "entrepreneurship, startups, management, marketing, finance, strategy",
        "AI": "machine learning, deep learning, neural networks, computer vision, NLP"
    }

    result = tshape_knapsack_hybrid(
        current_credits=current_credits,
        depth_targets=depth_targets,
        breadth_targets=breadth_targets,
        semantic_interests=semantic_interests,
        custom_categories=custom_categories,
        enhanced_categories=enhanced_categories,
        max_credits=30,
        study_type="magisterský navazující",
        fields_of_study=None,
        completed_courses=set(),
        alpha=1.0, beta=0.8, gamma=0.5, delta=1.0, epsilon=0.05, zeta=0.2,
        faculty="FI",
        model_name=None,  # Will auto-select best available model
        hybrid_alpha=0.7,  # 70% T-shape score
        hybrid_beta=0.3    # 30% semantic similarity
    )

    print("Chosen courses:")
    for c in result["chosen_courses"]:
        print(f"- {c.course_code} ({c.credits}) - {c.course_name}")
    
    print("\nSemantic scores for chosen courses:")
    for c in result["chosen_courses"][:3]:  # Show first 3
        if c.id in result["semantic_scores"]:
            scores = result["semantic_scores"][c.id]
            print(f"Course {c.course_code}:")
            print(f"  T-shape score: {scores['tshape_score']:.3f}")
            print(f"  Custom score: {scores['custom_score']:.3f}")
            print(f"  Enhanced score: {scores['enhanced_score']:.3f}")
            print(f"  Semantic score: {scores['semantic_score']:.3f}")
            print(f"  Hybrid score: {scores['hybrid_score']:.3f}")
            print()
