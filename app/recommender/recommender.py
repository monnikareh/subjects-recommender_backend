import json
import os
import re
import sys

import requests
from openai import OpenAI
from google import genai

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.recommender.embedder import get_embedding_manager, initialize_cache_with_all_courses
from app.db.database import get_courses_from_database

from app.logger_definition import logger

import pulp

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

    guaranteed_models = [
        "deepseek-r1:latest",
        "gpt-oss-b120:latest",
        "qwen3-coder:latest",
        "qwen2.5-coder:32b-instruct-q8_0"
    ]

    for model in guaranteed_models:
        if model in available_models:
            logger.info(f"Using guaranteed model: {model}")
            return model

    experimental_models = [
        "aya-expanse:latest",
        "mistral-small-3.2:latest",
        "phi-4:latest"
    ]

    for model in experimental_models:
        if model in available_models:
            logger.info(f"Using experimental model: {model}")
            return model

    if available_models:
        logger.warning(f"No preferred models available, using: {available_models[0]}")
        return available_models[0]

    logger.error("No models available, using default")
    return "deepseek-r1:latest"

def get_available_categories(faculty=None):
    """
    Get list of available course categories from the database.
    Returns a list of category names.
    """
    try:
        courses = get_courses_from_database(faculty=faculty)
        categories = list(set(c.category for c in courses if c.category))
        categories.sort()
        logger.info(f"Found {len(categories)} available categories")
        return categories
    except Exception as e:
        logger.error(f"Error fetching categories: {e}")
        return []


def map_sentence_to_category(sentence_description, available_categories=None, faculty=None):
    """
    Map a user's learning goal to the most appropriate category using Gemini first,
    then fall back to the default LLM if Gemini fails.

    Args:
        sentence_description: Natural language description of what the user wants to learn
        available_categories: List of available categories (if None, fetch from database)

    Returns:
        dict: {
            'category': 'mapped_category_name',
            'semantic_filter': 'refined_description_for_semantic_matching'
        }
    """
    try:
        if available_categories is None:
            available_categories = get_available_categories(faculty)

        if not available_categories:
            logger.error("No categories available for mapping")
            return {'category': None, 'semantic_filter': sentence_description}

        categories_text = "\n".join([f"- {cat}" for cat in available_categories])
        prompt = f"""You are an expert in university course categorization. Your task is to map a user's learning goal to the most appropriate course category and generate a refined description for semantic matching.

Available categories:
{categories_text}

User's learning goal: "{sentence_description}"

Respond ONLY with valid JSON in this exact format:
{{"category": "exact_category_name_from_list", "semantic_filter": "refined_description_for_semantic_matching"}}"""

        try:
            client = genai.Client()
            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=prompt,
            )
            content = response.text.strip()

            content = re.sub(r'^```(?:json)?\s*', '', content)
            content = re.sub(r'\s*```$', '', content)

            result = json.loads(content)
            if 'category' in result and 'semantic_filter' in result:
                if result['category'] in available_categories:
                    logger.info(f"Successfully mapped '{sentence_description}' to category '{result['category']}'")
                    return result
        except Exception as gemini_error:
            logger.warning(f"Gemini request failed ({gemini_error}), falling back to default LLM")

        client = OpenAI(
            base_url="https://chat.ai.e-infra.cz/api",
            api_key=os.getenv("E_INFRA_API_TOKEN")
        )
        response = client.chat.completions.create(
            model='deepseek-r1',
            messages=[
                {"role": "system",
                 "content": "You are an expert in computer science course categorization. Always respond with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=1000
        )
        msg = response.choices[0].message
        raw_text = msg.content or msg.reasoning_content

        if not raw_text:
            logger.warning("LLM returned empty response, using fallback")
            return {'category': None, 'semantic_filter': sentence_description}

        match = re.search(r'\{.*?\}', raw_text, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group(0))
                if 'category' in result and 'semantic_filter' in result:
                    if result['category'] in available_categories:
                        logger.info(
                            f"Successfully mapped '{sentence_description}' to category '{result['category']}' using fallback LLM")
                        return result
                    else:
                        logger.warning(f"LLM returned invalid category '{result['category']}', using fallback")
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse LLM JSON response: {e}")

        logger.warning(f"Using final fallback mapping for '{sentence_description}'")
        return {'category': None, 'semantic_filter': sentence_description}

    except Exception as e:
        logger.error(f"Error in map_sentence_to_category: {e}")
        return {'category': None, 'semantic_filter': sentence_description}

def process_sentence_categories(category_sentences_dict, available_categories=None, faculty=None):
    """
    Process a dictionary of sentence descriptions and map them to categories.
    The dictionary format allows specifying the position/index of each sentence.
    
    Args:
        category_sentences_dict: Dict of {index: sentence} (e.g., {0: "Programming in C#", 1: "Machine learning"})
        available_categories: List of available categories (if None, will fetch from database)
        faculty: str
    Returns:
        dict: {
            'mapped_categories': ['category1', 'category2', ...],
            'semantic_filters': {'category1': 'filter1', 'category2': 'filter2', ...},
            'index_mapping': {0: 'category1', 1: 'category2', ...}  # Maps original indices to categories
        }
    """
    if available_categories is None:
        available_categories = get_available_categories(faculty)

    available_categories = [
        c for c in available_categories
        if c.strip().lower() not in {"other"}
    ]

    mapped_categories = []
    semantic_filters = {}
    index_mapping = {}

    for index, sentence in category_sentences_dict.items():
        result = map_sentence_to_category(sentence, available_categories, faculty)
        
        if result['category']:
            mapped_categories.append(result['category'])
            semantic_filters[result['category']] = result['semantic_filter']
            index_mapping[index] = result['category']
            logger.info(f"Mapped sentence at index {index} ('{sentence}') to category '{result['category']}'")
        else:
            logger.warning(f"No category found for sentence at index {index}: '{sentence}'")
    
    return {
        'mapped_categories': mapped_categories,
        'semantic_filters': semantic_filters,
        'index_mapping': index_mapping
    }

def filter_and_score_courses(
        courses, current_credits, desired_targets,
        study_type=None, fields_of_study=None, target_filters=None,
        semantic_mode="marginal", semantic_threshold=0.7
):
    """
    Filter and score courses based on availability, study_type, fields_of_study,
    and marginal gain towards targets.
    
    Args:
        courses: List of Course objects to filter and score
        current_credits: Dictionary mapping category names to current credit counts
        desired_targets: Dictionary mapping category names to target credit amounts
        study_type: Optional study type filter (e.g., "bakalářský", "magisterský")
        fields_of_study: Optional list of field of study codes to filter
        target_filters: Optional dictionary of category-specific semantic filter texts
        semantic_mode: Semantic matching mode - "mandatory" or "marginal" (default: "marginal")
        semantic_threshold: Minimum similarity threshold for semantic matching (default: 0.7)
        
    Returns:
        tuple: (filtered_courses, scores, high_similarity_courses)
            - filtered_courses: List of courses that passed all filters
            - scores: Dictionary mapping course IDs to their scores
            - high_similarity_courses: List of courses with high semantic similarity
                                     (only populated in "mandatory" mode)
    
    Note:
        Courses are filtered by:
        - Category must be in desired_targets
        - Semester must be in allowed semesters
        - study_type match (if provided)
        - fields_of_study overlap (if provided)
        
        Scoring is based on:
        - Marginal gain towards target credits
        - Study type match bonus
        - Fields of study match bonus
        - Semantic similarity (if target_filters provided)
    """

    filtered_courses = []
    scores = {}
    high_similarity_courses = []  # For mandatory mode

    for course in courses:
        if course.category not in desired_targets:
            continue

        if course.semester not in ['podzim 2025', 'jaro 2026']:
            continue

        if study_type and course.study_type:
            allowed_types = {s.strip().lower() for s in course.study_type.split(",")}
            if study_type.lower() not in allowed_types:
                continue

        if fields_of_study and course.fields_of_study:
            allowed_fields = {s.strip() for s in course.fields_of_study.split(",")}
            if not (set(fields_of_study) & allowed_fields):
                continue

        # --- Scoring (objective contribution) ---
        category = course.category
        need = max(0, desired_targets.get(category, 0) - current_credits.get(category, 0))
        marginal_gain = min(course.credits or 0, need)

        score = marginal_gain

        # Bonus for matching study_type
        if study_type and course.study_type and study_type.lower() in course.study_type.lower():
            score += 0.5

        # Bonus for matching fields_of_study
        if fields_of_study and course.fields_of_study:
            if set(fields_of_study) & {s.strip() for s in course.fields_of_study.split(",")}:
                score += 0.5

        # Semantic similarity bonus
        if target_filters and category in target_filters:
            # Get the target text for this specific category
            target_texts = [t.strip() for t in target_filters[category].split(";") if t.strip()]

            try:
                course_text = get_embedding_manager().create_course_text(course)
                for target_text in target_texts:
                    similarity = get_embedding_manager().compute_semantic_similarity(course_text, target_text, course_id=course.id)

                    if semantic_mode == "marginal":
                        # Marginal Gain Scaling Mode: Multiply marginal gain by semantic similarity
                        score = score * (1 + similarity * 2)  # Scale factor based on similarity
                        print(
                            f"Course {course.course_code} ({category}): target: {target_text}, similarity={similarity:.3f}, scaled_score={score:.2f}")

                    elif semantic_mode == "mandatory":
                        # Mandatory High-Similarity Courses Mode: Mark high-similarity courses as mandatory
                        if similarity >= semantic_threshold:
                            high_similarity_courses.append(course)
                            print(
                                f"Course {course.course_code} ({category}): target: {target_text}, similarity={similarity:.3f} - MARKED AS MANDATORY")
                        else:
                            semantic_bonus = similarity * 10
                            score += semantic_bonus
                            print(
                                f"Course {course.course_code} ({category}): target: {target_text}, similarity={similarity:.3f}, bonus={semantic_bonus:.2f}")

            except Exception as e:
                print(f"Error computing similarity for {course.course_code}: {e}")

        scores[course.id] = score
        filtered_courses.append(course)

    return filtered_courses, scores, high_similarity_courses

def compute_targets(
    depth_categories,
    breadth_categories,
    max_credits,
    max_depth_cats=4,
):
    """
    Compute target credit allocations for depth and breadth categories.
    
    Allocates credits so that:
    - Depth always dominates breadth (depth categories get more credits)
    - Depth ratio adapts to category counts
    - Distribution is weighted (first categories get more credits)
    - Depth categories always have at least 1.5x more credits than breadth
    
    Args:
        depth_categories: List of depth (specialization) category names
        breadth_categories: List of breadth (general knowledge) category names
        max_credits: Maximum total credits to allocate
        max_depth_cats: Maximum number of depth categories to consider (default: 4)
        
    Returns:
        dict: Dictionary mapping category names to target credit amounts
        
    Raises:
        ValueError: If depth and breadth categories overlap or contain duplicates
        
    Note:
        The function ensures depth categories receive 50-90% of total credits
        based on the ratio of depth to breadth categories. Credits are distributed
        with higher weights for categories appearing earlier in the lists.
    """
    overlap = set(depth_categories) & set(breadth_categories)
    if overlap:
        raise ValueError(f"Depth and Breadth can't overlap: {overlap}")

    if len(set(depth_categories)) != len(depth_categories) or len(set(breadth_categories)) != len(
        breadth_categories):
        raise ValueError(
        f"Depth and Breadth can't have duplicate categories: {depth_categories}, {breadth_categories}")

    depth_categories = depth_categories[:max_depth_cats]

    depth_count = len(depth_categories)
    breadth_count = len(breadth_categories)

    min_depth_ratio = 0.5
    max_depth_ratio = 0.9
    dominance_factor = 1.5 # Determines what should be the differance between depth_cat credits and breadth_cat credits

    base = min_depth_ratio
    scale = max_depth_ratio - min_depth_ratio
    depth_ratio = base + scale * (depth_count / (depth_count + breadth_count))
    depth_ratio = min(max(depth_ratio, min_depth_ratio), max_depth_ratio)


    depth_budget = int(round(max_credits * depth_ratio))
    breadth_budget = max_credits - depth_budget

    # Combined ordering: depth always ranked before breadth
    combined_categories = depth_categories + breadth_categories
    total_count = len(combined_categories)

    # Highest weight for first depth category
    combined_weights = list(range(total_count, 0, -1))

    # Split weights back
    depth_weights = combined_weights[:len(depth_categories)]
    breadth_weights = combined_weights[len(depth_categories):]

    # Depth allocation
    depth_alloc = {
        cat: int(round(depth_budget * (w / sum(depth_weights))))
        for cat, w in zip(depth_categories, depth_weights)
    }

    # Breadth allocation
    breadth_alloc = {
        cat: int(round(breadth_budget * (w / sum(breadth_weights))))
        for cat, w in zip(breadth_categories, breadth_weights)
    }

    # Enforce dominance of depth categories constraint
    min_depth = min(depth_alloc.values())
    max_breadth = max(breadth_alloc.values(), default=0)

    if max_breadth > 0 and min_depth < max_breadth * dominance_factor:
        # Reduce breadth proportionally
        reduction_ratio = (min_depth / (max_breadth * dominance_factor))
        breadth_alloc = {
            cat: max(1, int(v * reduction_ratio))
            for cat, v in breadth_alloc.items()
        }

    return {**depth_alloc, **breadth_alloc}

def remove_duplicit_cats(depth_categories, breadth_categories):
    """
    Remove duplicate categories and ensure depth categories don't appear in breadth.
    
    This function:
    1. Removes any categories from breadth_categories that appear in depth_categories
    2. Removes duplicates from both lists while preserving order
    
    Args:
        depth_categories: List of depth category names
        breadth_categories: List of breadth category names
        
    Returns:
        tuple: (cleaned_depth_categories, cleaned_breadth_categories)
            - cleaned_depth_categories: Depth categories with duplicates removed
            - cleaned_breadth_categories: Breadth categories with duplicates removed
                                         and depth categories excluded
    """
    breadth_categories = [c for c in breadth_categories if c not in depth_categories]

    def unique_preserve_order(lst):
        """Remove duplicates from list while preserving order."""
        seen = {}
        result = []
        for x in lst:
            if x not in seen:
                result.append(x)
                seen[x] = True
        return result

    depth_categories = unique_preserve_order(depth_categories)
    breadth_categories = unique_preserve_order(breadth_categories)

    return depth_categories, breadth_categories


def generate_recommendations(
    current_credits,
    desired_targets,
    max_credits=30,
    study_type=None,
    fields_of_study=None,
    completed_courses=None,
    target_filters=None,
    semantic_mode="marginal",
    semantic_threshold=0.7,
    max_overage=5,
    faculty=None
):
    """
    Generate course recommendations using linear optimization.
    
    This function uses a T-shape approach to recommend courses that balance
    depth (specialization) and breadth (general knowledge). It uses linear
    programming to optimize course selection based on:
    - Target credits per category
    - Current credits per category
    - Course scores (marginal gain, semantic similarity)
    - Constraints (max credits, category minimums)
    
    Args:
        current_credits: Dictionary mapping category names to current credit counts
        desired_targets: Dictionary mapping category names to target credit amounts
        max_credits: Maximum total credits to recommend (default: 30)
        study_type: Optional study type filter (e.g., "bakalářský", "magisterský")
        fields_of_study: Optional list of field of study codes to filter courses
        completed_courses: Optional set/list of course codes to exclude (default: empty set)
        target_filters: Optional dictionary of category-specific semantic filter texts
        semantic_mode: Semantic matching mode - "mandatory" or "marginal" (default: "marginal")
        semantic_threshold: Minimum similarity threshold for semantic matching (default: 0.7)
        max_overage: Maximum credits allowed over max_credits (default: 5)
        faculty: Optional faculty code to filter courses
        
    Returns:
        List[Course]: List of recommended courses sorted by score (highest first)
        
    Note:
        The optimization problem ensures:
        - At least one course per category
        - Minimum credits per category (20% of target or 1 credit)
        - Maximum credits per category (target + 3)
        - Total credits within max_credits + max_overage
        - High-similarity courses are mandatory in "mandatory" mode
    """
    completed_courses = completed_courses or set()
    courses = [c for c in get_courses_from_database(faculty=faculty, is_offered=True) if c.course_code not in completed_courses]

    # Initialize embedding cache with all courses
    initialize_cache_with_all_courses(courses)

    # Step 1: filter + score
    courses, values, high_similarity_courses = filter_and_score_courses(
        courses, current_credits, desired_targets,
        study_type=study_type,
        fields_of_study=fields_of_study,
        target_filters=target_filters,
        semantic_mode=semantic_mode,
        semantic_threshold=semantic_threshold
    )

    prob = pulp.LpProblem("course_selection", pulp.LpMaximize)
    x = {c.id: pulp.LpVariable(f"x_{c.id}", cat="Binary") for c in courses}

    # Step 1.2: soft category minimums with slack variables
    slack = {cat: pulp.LpVariable(f"slack_{cat}", lowBound=0) for cat in desired_targets}

    for cat, target in desired_targets.items():
        # Upper bound constraint
        # It sums up credits of all courses that were selected => x[c.id] == 1
        prob += (
            pulp.lpSum((c.credits or 0) * x[c.id] for c in courses if c.category == cat)
            <= target + 3
        )
        
        # Minimum course constraint - ensure at least one course per category
        category_courses = [c for c in courses if c.category == cat]
        if category_courses:
            prob += pulp.lpSum(x[c.id] for c in category_courses) >= 1
        
        # Minimum credit constraint - ensure meaningful coverage
        # Use a minimum of 1 credit or 20% of target, whichever is higher
        min_credits = max(1, int(target * 0.2))
        prob += (
            pulp.lpSum((c.credits or 0) * x[c.id] for c in courses if c.category == cat)
            >= min_credits - slack[cat]
        )

    # Step 3: total credit budget with optional overage
    credit_overage = pulp.LpVariable("credit_overage", lowBound=0, upBound=max_overage)
    prob += pulp.lpSum((c.credits or 0) * x[c.id] for c in courses) <= max_credits + credit_overage

    # Step 2: objective with penalties
    penalty_weight = 10
    overage_penalty = 5
    prob += (
        pulp.lpSum(values[c.id] * x[c.id] for c in courses)
        - pulp.lpSum(penalty_weight * slack[cat] for cat in desired_targets)
        - overage_penalty * credit_overage
    )

    # Step 3.5: (Optional) Mandatory high-similarity courses
    if semantic_mode == "mandatory" and high_similarity_courses:
        print(f"\nAdding {len(high_similarity_courses)} mandatory high-similarity courses:")
        for course in high_similarity_courses:
            if course.id in x:
                prob += x[course.id] == 1
                print(f"  - {course.course_code}: {course.course_name}")
            else:
                print(f"  - {course.course_code}: NOT AVAILABLE (filtered out)")

    # Step 5: solve
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    chosen = [c for c in courses if pulp.value(x[c.id]) == 1]

    # Sort chosen courses by their value (descending)
    chosen_sorted = sorted(chosen, key=lambda c: values.get(c.id, 0), reverse=True)

    return chosen_sorted