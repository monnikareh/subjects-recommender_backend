import os
import json
import time
import hashlib
import pickle
from collections import defaultdict
import logging
from pathlib import Path

import pulp
import requests
from openai import OpenAI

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

def get_recommended_model():
    """
    Get a recommended model from CERIT-SC Chat AI.
    Prefers guaranteed models, falls back to experimental ones.
    """
    available_models = get_available_models()
    
    # Preferred guaranteed models (in order of preference)
    guaranteed_models = [
        "deepseek-r1:latest",
        "gpt-oss-b120:latest", 
        "qwen3-coder:latest",
        "qwen2.5-coder:32b-instruct-q8_0"
    ]
    
    # Check for guaranteed models first
    for model in guaranteed_models:
        if model in available_models:
            logger.info(f"Using guaranteed model: {model}")
            return model
    
    # Fall back to experimental models
    experimental_models = [
        "aya-expanse:latest",
        "mistral-small-3.2:latest",
        "phi-4:latest"
    ]
    
    for model in experimental_models:
        if model in available_models:
            logger.info(f"Using experimental model: {model}")
            return model
    
    # Fall back to any available model
    if available_models:
        logger.warning(f"No preferred models available, using: {available_models[0]}")
        return available_models[0]
    
    # Ultimate fallback
    logger.error("No models available, using default")
    return "deepseek-r1:latest"

def get_course_weights_llm_batch(courses, depth_cats, breadth_cats, model_name="deepseek-r1:latest", batch_size=10, use_cache=True):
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
            # Use OpenAI client for CERIT-SC Chat AI
            client = get_openai_client()
            
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            
            content = response.choices[0].message.content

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

def get_course_weights_llm(course, depth_cats, breadth_cats, model_name="deepseek-r1:latest"):
    """
    Legacy function for single course - kept for compatibility.
    """
    return get_course_weights_llm_batch([course], depth_cats, breadth_cats, model_name, 1)[course.id]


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
# Scoring & filter function (uses LLM weights)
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
                             faculty="FI", model_name=None, batch_size=10, use_cache=True, fast_mode=False):
    """
    Main orchestrator:
      - loads courses from DB
      - computes LLM soft-weights for each course w.r.t. requested categories
      - filters & scores courses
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

    # Filter and compute scores using LLM-derived weights
    weights = {"alpha":alpha, "beta":beta, "gamma":gamma, "delta":delta, "epsilon":epsilon, "zeta":zeta}
    filtered_courses, scores, llm_weights = filter_and_score_courses_llm(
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
        fast_mode=fast_mode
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

    result = tshape_knapsack_with_llm(
        current_credits=current_credits,
        depth_targets=depth_targets,
        breadth_targets=breadth_targets,
        max_credits=30,
        study_type="magisterský navazující",
        fields_of_study=None,
        completed_courses=set(),
        alpha=1.0, beta=0.8, gamma=0.5, delta=1.0, epsilon=0.05, zeta=0.2,
        faculty="FI",
        model_name=None  # Will auto-select best available model
    )

    print("Chosen:", [f"{c.course_code} ({c.credits}) - {c.course_name}" for c in result["chosen_courses"]])
    # Optional: inspect LLM weights for a few courses:
    for cid, w in list(result["llm_weights"].items())[:5]:
        print("Course", cid, "weights:", w)
