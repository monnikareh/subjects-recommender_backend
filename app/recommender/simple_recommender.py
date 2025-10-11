'''
🔹 2. LLM-based refinement (contextual & nuanced)

Once you have a shortlist (say top 10–20 courses per skill), pass them into an LLM prompt like:

"Given the student skill gap is 'data visualization in Python', rank the following courses by relevance. Consider synonyms, related concepts, and whether the course provides depth or breadth. Output a score from 1–10 with justification."

This lets the LLM account for:

Synonyms and conceptual overlaps ('data viz' ↔ 'dashboards', 'matplotlib' ↔ 'plotting').

Depth vs. breadth (LLM can tell if it's an intro vs. advanced).

Pedagogical relevance (LLM can pick up cues like "project-based", "applied", "theory-heavy").

🔹 3. Combination step

Use the scores from embedding + LLM ranking as weights in your optimization algorithm (so credits + relevance guide the final selection).

LLM can then also explain:
"Course A is highly relevant because it covers hands-on visualization in Python, aligning with the requested depth skill."
'''
import os
import sys

# Project root: subjects-recommender_backend
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)  # insert at 0 to prioritize local packages

from app.recommender.embedder import get_embedding_manager, compute_semantic_similarity, \
    initialize_cache_with_all_courses
from app.subjects_update.db.database import get_courses_from_database
from collections import defaultdict
import requests
from openai import OpenAI

from app.logger_definition import logger

import numpy as np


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


def map_sentence_to_category(sentence_description, available_categories=None):
    """
    Use LLM to map a sentence description to the most appropriate category
    and generate additional semantic filters.
    
    Args:
        sentence_description: Natural language description of what the user wants to learn
        available_categories: List of available categories (if None, will fetch from database)
    
    Returns:
        dict: {
            'category': 'mapped_category_name',
            'semantic_filter': 'refined_description_for_semantic_matching'
        }
    """
    try:
        if available_categories is None:
            available_categories = get_available_categories()
        
        if not available_categories:
            logger.error("No categories available for mapping")
            return {'category': None, 'semantic_filter': sentence_description}
        
        # Prepare the prompt for the LLM
        categories_text = "\n".join([f"- {cat}" for cat in available_categories])
        
        prompt = f"""You are an expert in university course categorization. Your task is to map a user's learning goal to the most appropriate course category and generate a refined description for semantic matching.

Available categories:
{categories_text}

User's learning goal: "{sentence_description}"

Please analyze the user's goal and:
1. Select the most appropriate category from the list above
2. Generate a refined, specific description that would be good for semantic matching with course content

Respond ONLY with valid JSON in this exact format:
{{"category": "exact_category_name_from_list", "semantic_filter": "refined_description_for_semantic_matching"}}

Examples:
- Input: "Programming in C# language" 
  Output: {{"category": "Programming & Languages", "semantic_filter": "C# programming, .NET development, object-oriented programming"}}

- Input: "I want to learn about machine learning algorithms"
  Output: {{"category": "Machine Learning & AI", "semantic_filter": "machine learning algorithms, supervised learning, unsupervised learning, neural networks"}}

IMPORTANT: 
- Respond with ONLY the JSON object, no additional text
- The category must exactly match one from the list above
- Do not include any explanations or additional text outside the JSON"""

        # Get the LLM client and make the request
        client = get_openai_client()
        model = get_recommended_model()
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert in computer science course categorization. Always respond with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        # Parse the response
        content = response.choices[0].message.content.strip()
        logger.info(f"LLM response for '{sentence_description}': {content}")
        
        import json
        try:
            result = json.loads(content)
            if 'category' in result and 'semantic_filter' in result:
                # Validate that the category exists in our list
                if result['category'] in available_categories:
                    logger.info(f"Successfully mapped '{sentence_description}' to category '{result['category']}'")
                    return result
                else:
                    logger.warning(f"LLM returned invalid category '{result['category']}', using fallback")
            else:
                logger.warning("LLM response missing required fields, using fallback")
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM JSON response: {e}, using fallback")
        
        # Fallback: return the original sentence as semantic filter
        logger.warning(f"Using fallback mapping for '{sentence_description}'")
        return {
            'category': None,  # Will be handled by the calling function
            'semantic_filter': sentence_description
        }
        
    except Exception as e:
        logger.error(f"Error in map_sentence_to_category: {e}")
        return {
            'category': None,
            'semantic_filter': sentence_description
        }

def process_sentence_categories(category_sentences_dict, available_categories=None):
    """
    Process a dictionary of sentence descriptions and map them to categories.
    The dictionary format allows specifying the position/index of each sentence.
    
    Args:
        category_sentences_dict: Dict of {index: sentence} (e.g., {0: "Programming in C#", 1: "Machine learning"})
        available_categories: List of available categories (if None, will fetch from database)
    
    Returns:
        dict: {
            'mapped_categories': ['category1', 'category2', ...],
            'semantic_filters': {'category1': 'filter1', 'category2': 'filter2', ...},
            'index_mapping': {0: 'category1', 1: 'category2', ...}  # Maps original indices to categories
        }
    """
    if available_categories is None:
        available_categories = get_available_categories()

    available_categories = [
        c for c in available_categories
        if c.strip().lower() not in {"other"}
    ]

    mapped_categories = []
    semantic_filters = {}
    index_mapping = {}

    for index, sentence in category_sentences_dict.items():
        result = map_sentence_to_category(sentence, available_categories)
        
        if result['category']:
            mapped_categories.append(result['category'])
            semantic_filters[result['category']] = result['semantic_filter']
            index_mapping[index] = result['category']
            logger.info(f"Mapped sentence at index {index} ('{sentence}') to category '{result['category']}'")
        else:
            # If no category was found, we'll use the sentence as a custom category
            # This will be handled by the calling function
            logger.warning(f"No category found for sentence at index {index}: '{sentence}'")
    
    return {
        'mapped_categories': mapped_categories,
        'semantic_filters': semantic_filters,
        'index_mapping': index_mapping
    }


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def filter_and_score_courses(
        courses, current_credits, desired_targets,
        study_type=None, fields_of_study=None,
        completed_courses=None, target_filters=None,
        semantic_mode="marginal", semantic_threshold=0.7
):
    """
    Filter and score courses based on availability, study_type, fields_of_study,
    prerequisites, and marginal gain towards targets.
    """
    if completed_courses is None:
        completed_courses = set()

    filtered_courses = []
    scores = {}
    high_similarity_courses = []  # For mandatory mode

    for c in courses:
        if c.category not in desired_targets:
            continue

        if c.is_offered != "Ano":
            continue

        if study_type and c.study_type:
            allowed_types = {s.strip().lower() for s in c.study_type.split(",")}
            if study_type.lower() not in allowed_types:
                continue

        if fields_of_study and c.fields_of_study:
            allowed_fields = {s.strip() for s in c.fields_of_study.split(",")}
            if not (set(fields_of_study) & allowed_fields):
                continue

        '''
        if c.prerequisites:
            #print(c.prerequisites)
            prereq_text = c.prerequisites.strip()
            if any(op in prereq_text for op in ['&&', '||', '!', 'NOW']):
                # For complex prerequisites, we'll skip the filtering for now
                # TODO: Implement proper logical prerequisite parsing
                pass
            else:
                # Simple comma-separated prerequisites
                prereqs = {p.strip() for p in prereq_text.split(",") if p.strip()}
                if prereqs and not prereqs.issubset(completed_courses):
                    continue
        '''
        # --- Scoring (objective contribution) ---
        cat = c.category
        need = max(0, desired_targets.get(cat, 0) - current_credits.get(cat, 0))
        marginal_gain = min(c.credits or 0, need)

        score = marginal_gain

        # Bonus for matching study_type
        if study_type and c.study_type and study_type.lower() in c.study_type.lower():
            score += 0.5

        # Bonus for matching fields_of_study
        if fields_of_study and c.fields_of_study:
            if set(fields_of_study) & {s.strip() for s in c.fields_of_study.split(",")}:
                score += 0.5

        # --- semantic similarity bonus ---
        if target_filters and cat in target_filters:
            # Get the target text for this specific category
            target_texts = [t.strip() for t in target_filters[cat].split(";") if t.strip()]

            try:
                course_text = get_embedding_manager().create_course_text(c)
                for target_text in target_texts:
                    similarity = compute_semantic_similarity(course_text, target_text, course_id=c.id)

                    if semantic_mode == "marginal":
                        # Marginal Gain Scaling Mode: Multiply marginal gain by semantic similarity
                        score = score * (1 + similarity * 2)  # Scale factor based on similarity
                        print(
                            f"Course {c.course_code} ({cat}): target: {target_text}, similarity={similarity:.3f}, scaled_score={score:.2f}")

                    elif semantic_mode == "mandatory":
                        # Mandatory High-Similarity Courses Mode: Mark high-similarity courses as mandatory
                        if similarity >= semantic_threshold:
                            high_similarity_courses.append(c)
                            print(
                                f"Course {c.course_code} ({cat}): target: {target_text}, similarity={similarity:.3f} - MARKED AS MANDATORY")
                        else:
                            # Still add some bonus for lower similarity
                            semantic_bonus = similarity * 10
                            score += semantic_bonus
                            print(
                                f"Course {c.course_code} ({cat}): target: {target_text}, similarity={similarity:.3f}, bonus={semantic_bonus:.2f}")

            except Exception as e:
                print(f"Error computing similarity for {c.course_code}: {e}")

        scores[c.id] = score
        filtered_courses.append(c)

    return filtered_courses, scores, high_similarity_courses


def compute_targets(depth_categories, breadth_categories, max_credits,
                    depth_ratio=0.7, max_depth_cats=4):
    """Allocate desired credits per category based on T-shape ranking (depth & breadth)."""

    overlap = set(depth_categories) & set(breadth_categories)
    if overlap:
        raise ValueError(f"Depth and Breadth can't have overlapping categories: {overlap}")

    if len(set(depth_categories)) != len(depth_categories) or len(set(breadth_categories)) != len(breadth_categories):
        raise ValueError(f"Depth and Breadth can't have duplicate categories: {depth_categories}, {breadth_categories}")

    depth_budget = int(max_credits * depth_ratio)
    breadth_budget = max_credits - depth_budget

    # --- Depth allocation ---
    depth_cats = depth_categories[:max_depth_cats]
    depth_weights = list(range(len(depth_cats), 0, -1))  # e.g. [3,2,1]
    total_depth_w = sum(depth_weights)
    depth_alloc = {
        cat: max(1, int(depth_budget * (w / total_depth_w)))
        for cat, w in zip(depth_cats, depth_weights)
    }

    # --- Breadth allocation ---
    breadth_cats = breadth_categories  # keep all categories
    breadth_weights = list(range(len(breadth_cats), 0, -1))  # [n, n-1, ..., 1]
    total_breadth_w = sum(breadth_weights)
    breadth_alloc = {
        cat: max(1, int(round(breadth_budget * (w / total_breadth_w))))
        for cat, w in zip(breadth_cats, breadth_weights)
    }

    return {**depth_alloc, **breadth_alloc}

def remove_duplicit_cats(depth_categories, breadth_categories):
    depth_set = set(depth_categories)
    breadth_set = set(breadth_categories)

    overlap = depth_set & breadth_set
    if overlap:
        print(f"[INFO] Removing overlapping categories from breadth: {sorted(overlap)}")
        breadth_set -= overlap

    depth_categories = list(depth_set)
    breadth_categories = list(breadth_set)

    return depth_categories, breadth_categories

def build_prereq_graph(courses):
    """Build graph: course_code -> list of prereq codes."""
    graph = defaultdict(list)
    for c in courses:
        if c.prerequisites:
            prereq_ids = {p.strip() for p in c.prerequisites.split(",")}
            for prereq in prereq_ids:
                graph[c.course_code].append(prereq)
    return graph


def get_all_prereqs(course_code, graph, visited=None):
    """Recursively collect all prerequisites for a course."""
    if visited is None:
        visited = set()
    if course_code not in graph:
        return set()
    for prereq in graph[course_code]:
        if prereq not in visited:
            visited.add(prereq)
            visited |= get_all_prereqs(prereq, graph, visited)
    return visited
import pulp

def knapsack_recommendation(
    current_credits,
    desired_targets,
    max_credits=30,
    study_type=None,
    fields_of_study=None,
    completed_courses=None,
    target_filters=None,
    semantic_mode="marginal",
    semantic_threshold=0.7,
    max_overage=5,  # maximum extra credits allowed
    faculty=None  # faculty filter
):
    courses = get_courses_from_database(faculty=faculty)
    completed_courses = completed_courses or set()

    # Initialize embedding cache with all courses
    initialize_cache_with_all_courses(courses)

    # --- Step 1: filter + score ---
    courses, values, high_similarity_courses = filter_and_score_courses(
        courses, current_credits, desired_targets,
        study_type=study_type,
        fields_of_study=fields_of_study,
        completed_courses=completed_courses,
        target_filters=target_filters,
        semantic_mode=semantic_mode,
        semantic_threshold=semantic_threshold
    )

    prob = pulp.LpProblem("course_selection", pulp.LpMaximize)
    x = {c.id: pulp.LpVariable(f"x_{c.id}", cat="Binary") for c in courses}

    # --- Step 1.2: soft category minimums with slack variables ---
    slack = {cat: pulp.LpVariable(f"slack_{cat}", lowBound=0) for cat in desired_targets}

    for cat, target in desired_targets.items():
        # Upper bound constraint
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

    # --- Step 3: total credit budget with optional overage ---
    credit_overage = pulp.LpVariable("credit_overage", lowBound=0, upBound=max_overage)
    prob += pulp.lpSum((c.credits or 0) * x[c.id] for c in courses) <= max_credits + credit_overage

    # --- Step 2: objective with penalties ---
    penalty_weight = 10
    overage_penalty = 5
    prob += (
        pulp.lpSum(values[c.id] * x[c.id] for c in courses)
        - pulp.lpSum(penalty_weight * slack[cat] for cat in desired_targets)
        - overage_penalty * credit_overage
    )

    # --- Step 3.5: Mandatory high-similarity courses ---
    if semantic_mode == "mandatory" and high_similarity_courses:
        print(f"\nAdding {len(high_similarity_courses)} mandatory high-similarity courses:")
        for course in high_similarity_courses:
            if course.id in x:
                prob += x[course.id] == 1
                print(f"  - {course.course_code}: {course.course_name}")
            else:
                print(f"  - {course.course_code}: NOT AVAILABLE (filtered out)")

    # --- Step 4: prerequisite constraints ---
    graph = build_prereq_graph(courses)
    added_prereqs = []

    for c in courses:
        if not c.prerequisites:
            continue
        prereq_text = c.prerequisites.strip()
        if any(op in prereq_text for op in ['&&', '||', '!', 'NOW']):
            continue

        all_prereqs = get_all_prereqs(c.course_code, graph)
        for prereq_code in all_prereqs:
            if prereq_code in completed_courses:
                continue
            prereq_course = next((pc for pc in courses if pc.course_code == prereq_code), None)
            if prereq_course:
                prob += x[c.id] <= x[prereq_course.id]
                added_prereqs.append((c.course_code, prereq_code))

    if added_prereqs:
        print(f"Added {len(added_prereqs)} prerequisite constraints:")
        for course, prereq in added_prereqs:
            print(f"  - {course} requires {prereq}")
    else:
        print("No prerequisite constraints were added.")

    # --- Step 5: solve ---
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    chosen = [c for c in courses if pulp.value(x[c.id]) == 1]
    return chosen

if __name__ == "__main__":
    '''
    depth = ["Project Management", "Programming & Languages"]
    breadth = ["Human-Computer Interaction & Graphic Design", "Natural Language Processing", "Networks & Security"]

    print("=== Basic Recommendation (without semantic similarity) ===")
    # Test basic functionality first
    targets = compute_targets(depth, breadth, max_credits=50, depth_ratio=0.7)
    current_credits = {cat: 0 for cat in targets}

    try:
        chosen = knapsack_recommendation(
            current_credits=current_credits,
            desired_targets=targets,
            max_credits=50,
            faculty='FI'
        )

        print(f"Targets: {targets}")
        print(f"\nChosen courses ({len(chosen)} total):")
        for course in chosen:
            print(f"- {course.course_code}: {course.course_name} ({course.credits} ECTS, {course.category})")

        print(f"\nTotal credits: {sum(c.credits or 0 for c in chosen)}")

    except Exception as e:
        print(f"Error in basic recommendation: {e}")

    # Test enhanced functionality with semantic similarity
    print("\n=== Enhanced Recommendation with Semantic Similarity ===")
    category_target_texts = {
        "Programming & Languages": "Development in C#",
    }

    # Test both semantic modes
    modes = [
        ("marginal", "Marginal Gain Scaling Mode"),
        ("mandatory", "Mandatory High-Similarity Courses Mode")
    ]

    for mode, description in modes:
        print(f"\n--- {description} ---")
        try:
            chosen = knapsack_recommendation(
                current_credits=current_credits,
                desired_targets=targets,
                max_credits=50,
                target_filters={},
                semantic_mode=mode,
                semantic_threshold=0.5,
                faculty='FI'
            )

            print(f"\nTargets: {targets}")
            print(f"\nChosen courses ({len(chosen)} total):")
            for course in chosen:
                print(f"- {course.course_code}: {course.course_name} ({course.credits} ECTS, {course.category})")

            print(f"\nTotal credits: {sum(c.credits or 0 for c in chosen)}")
        except Exception as e:
            print(f"Error in {description.lower()}: {e}")
'''
    # Test new sentence-based functionality with dictionary format
    print("\n=== Sentence-Based Category Mapping (Dictionary Format) ===")
    depth = ["Project Management"]
    breadth = ["Human-Computer Interaction & Graphic Design", "Natural Language Processing", "Networks & Security"]
    
    # Dictionary format: {index: sentence} - allows specifying position in the array
    depth_sentences = {0: "Programming in C# language", 1: "Machine learning and AI"}
    breadth_sentences = {}

    print("Testing sentence-to-category mapping with dictionary format:")
    print(f"Depth sentences: {depth_sentences}")

    semantic_filters = {"Project Management": "T-Shape"}
    available_categories = get_available_categories()

    # Process depth sentences if provided
    if depth_sentences:
        logger.info("Processing depth sentences with LLM")

        # Dictionary format: {index: sentence}
        depth_result = process_sentence_categories(depth_sentences, available_categories)

        for index, category_name in depth_result['index_mapping'].items():
            depth.insert(index, category_name)

        semantic_filters.update(depth_result['semantic_filters'])

    # Process breadth sentences if provided
    if breadth_sentences:
        # Dictionary format: {index: sentence}
        breadth_result = process_sentence_categories(breadth_sentences, available_categories)

        for index, category_name in breadth_result['index_mapping'].items():
            depth.insert(index, category_name)

        semantic_filters.update(breadth_result['semantic_filters'])

    depth, breadth = remove_duplicit_cats(depth, breadth)

    # Compute targets using the final categories
    targets = compute_targets(depth, breadth, max_credits=50, depth_ratio=0.7)

    chosen = knapsack_recommendation(
        current_credits={},
        desired_targets=targets,
        max_credits=50,
        target_filters=semantic_filters,
        semantic_mode='mandatory',
        semantic_threshold=0.5,
        faculty='FI'  # Default faculty for testing
    )

    print(depth)
    print(breadth)
    print(semantic_filters)
    print(f"\nTargets: {targets}")
    print(f"\nChosen courses ({len(chosen)} total):")
    for course in chosen:
        print(f"- {course.course_code}: {course.course_name} ({course.credits} ECTS, {course.category})")

'''
    try:
        chosen = knapsack_recommendation(
            current_credits=current_credits,
            desired_targets=targets,
            max_credits=30,
            faculty='FI'
        )

        print(f"Targets: {targets}")
        print(f"\nChosen courses ({len(chosen)} total):")
        for course in chosen:
            print(f"- {course.course_code}: {course.course_name} ({course.credits} ECTS, {course.category})")

        print(f"\nTotal credits: {sum(c.credits or 0 for c in chosen)}")

    except Exception as e:
        print(f"Error in basic recommendation: {e}")
'''
