import os
import sys

'''
🔹 2. LLM-based refinement (contextual & nuanced)

Once you have a shortlist (say top 10–20 courses per skill), pass them into an LLM prompt like:

“Given the student skill gap is ‘data visualization in Python’, rank the following courses by relevance. Consider synonyms, related concepts, and whether the course provides depth or breadth. Output a score from 1–10 with justification.”

This lets the LLM account for:

Synonyms and conceptual overlaps (‘data viz’ ↔ ‘dashboards’, ‘matplotlib’ ↔ ‘plotting’).

Depth vs. breadth (LLM can tell if it’s an intro vs. advanced).

Pedagogical relevance (LLM can pick up cues like “project-based”, “applied”, “theory-heavy”).

🔹 3. Combination step

Use the scores from embedding + LLM ranking as weights in your optimization algorithm (so credits + relevance guide the final selection).

LLM can then also explain:
“Course A is highly relevant because it covers hands-on visualization in Python, aligning with the requested depth skill.”
'''
import os
import sys

# Project root: subjects-recommender_backend
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)  # insert at 0 to prioritize local packages

from app.recommender.embedder import get_embedding_manager, compute_semantic_similarity
from app.subjects_update.db.database import get_courses_from_database
import pulp
from collections import defaultdict
import faiss

import numpy as np


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def filter_and_score_courses(
        courses, current_credits, desired_targets,
        study_type=None, fields_of_study=None,
        completed_courses=None, category_target_texts=None,
        semantic_priority_mode="additive", semantic_threshold=0.7
):
    """
    Filter and score courses based on availability, study_type, fields_of_study,
    prerequisites, and marginal gain towards targets.
    
    Args:
        semantic_priority_mode: How to handle semantic similarity
            - "additive": Add semantic bonus to score (default)
            - "marginal": Multiply marginal gain by semantic similarity
            - "mandatory": Force high-similarity courses to be selected
        semantic_threshold: Minimum similarity to consider course "high-similarity" (default: 0.7)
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

        # Study type filtering
        if study_type and c.study_type:
            allowed_types = {s.strip().lower() for s in c.study_type.split(",")}
            if study_type.lower() not in allowed_types:
                continue

        # Fields of study filtering
        if fields_of_study and c.fields_of_study:
            allowed_fields = {s.strip() for s in c.fields_of_study.split(",")}
            if not (set(fields_of_study) & allowed_fields):
                continue

        # Prerequisites filtering
        if c.prerequisites:
            # Parse prerequisites more intelligently
            prereq_text = c.prerequisites.strip()
            # Skip complex logical expressions for now (they need more sophisticated parsing)
            if any(op in prereq_text for op in ['&&', '||', '!', 'NOW']):
                # For complex prerequisites, we'll skip the filtering for now
                # This allows courses like IB111 and IB113 to be considered
                # TODO: Implement proper logical prerequisite parsing
                pass
            else:
                # Simple comma-separated prerequisites
                prereqs = {p.strip() for p in prereq_text.split(",") if p.strip()}
                if prereqs and not prereqs.issubset(completed_courses):
                    continue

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

        # --- Category-specific semantic similarity handling ---
        similarity = 0.0
        if category_target_texts and cat in category_target_texts:
            # Get the target text for this specific category
            target_text = category_target_texts[cat]
            
            try:
                # Use the improved compute_semantic_similarity function
                # It will automatically use stored embeddings if available
                course_text = get_embedding_manager().create_course_text(c)
                similarity = compute_semantic_similarity(course_text, target_text, course_id=c.id)
                
                # Handle different semantic priority modes
                if semantic_priority_mode == "additive":
                    # Option 1: Add semantic bonus to score
                    semantic_bonus = similarity * 20  # High weight for semantic relevance
                    score += semantic_bonus
                    print(f"Course {c.course_code} ({cat}): similarity={similarity:.3f}, bonus={semantic_bonus:.2f}")
                    
                elif semantic_priority_mode == "marginal":
                    # Option 1: Multiply marginal gain by semantic similarity
                    # This makes semantic similarity part of the marginal gain
                    score = score * (1 + similarity * 2)  # Scale factor based on similarity
                    print(f"Course {c.course_code} ({cat}): similarity={similarity:.3f}, scaled_score={score:.2f}")
                    
                elif semantic_priority_mode == "mandatory":
                    # Option 2: Mark high-similarity courses as mandatory
                    if similarity >= semantic_threshold:
                        high_similarity_courses.append(c)
                        print(f"Course {c.course_code} ({cat}): similarity={similarity:.3f} - MARKED AS MANDATORY")
                    else:
                        # Still add some bonus for lower similarity
                        semantic_bonus = similarity * 10
                        score += semantic_bonus
                        print(f"Course {c.course_code} ({cat}): similarity={similarity:.3f}, bonus={semantic_bonus:.2f}")
                
            except Exception as e:
                print(f"Error computing similarity for {c.course_code}: {e}")

        scores[c.id] = score
        filtered_courses.append(c)

    return filtered_courses, scores, high_similarity_courses


def compute_targets(depth_categories, breadth_categories, max_credits,
                    depth_ratio=0.7, max_depth_cats=4):
    """Allocate desired credits per category based on T-shape ranking (depth & breadth)."""
    depth_budget = int(max_credits * depth_ratio)
    breadth_budget = max_credits - depth_budget

    # --- Depth allocation ---
    depth_cats = depth_categories[:max_depth_cats]
    depth_weights = list(range(len(depth_cats), 0, -1))  # e.g. [3,2,1]
    total_depth_w = sum(depth_weights)
    depth_alloc = {
        cat: int(depth_budget * (w / total_depth_w))
        for cat, w in zip(depth_cats, depth_weights)
    }

    # --- Breadth allocation ---
    breadth_weights = list(range(len(breadth_categories), 0, -1))  # e.g. [2,1]
    total_breadth_w = sum(breadth_weights) if breadth_weights else 1
    breadth_alloc = {
        cat: int(breadth_budget * (w / total_breadth_w))
        for cat, w in zip(breadth_categories, breadth_weights)
    }

    return {**depth_alloc, **breadth_alloc}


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


def knapsack_recommendation(current_credits, desired_targets, max_credits=30,
                            study_type=None, fields_of_study=None, completed_courses=None,
                            category_target_texts=None, semantic_priority_mode="additive", 
                            semantic_threshold=0.7):
    courses = get_courses_from_database(faculty='FI')
    completed_courses = completed_courses or set()

    # --- Step 1: filter + score ---
    courses, values, high_similarity_courses = filter_and_score_courses(
        courses, current_credits, desired_targets,
        study_type=study_type,
        fields_of_study=fields_of_study,
        completed_courses=completed_courses,
        category_target_texts=category_target_texts,
        semantic_priority_mode=semantic_priority_mode,
        semantic_threshold=semantic_threshold
    )

    prob = pulp.LpProblem("course_selection", pulp.LpMaximize)
    x = {c.id: pulp.LpVariable(f"x_{c.id}", cat="Binary") for c in courses}

    # --- Step 2: objective ---
    prob += pulp.lpSum(values[c.id] * x[c.id] for c in courses)

    # --- Step 3: credit budget ---
    prob += pulp.lpSum((c.credits or 0) * x[c.id] for c in courses) <= max_credits

    # --- Step 3.5: Mandatory high-similarity courses (for mandatory mode) ---
    if semantic_priority_mode == "mandatory" and high_similarity_courses:
        print(f"\nAdding {len(high_similarity_courses)} mandatory high-similarity courses:")
        for course in high_similarity_courses:
            if course.id in x:  # Make sure course is in the filtered list
                prob += x[course.id] == 1  # Force selection
                print(f"  - {course.course_code}: {course.course_name}")
            else:
                print(f"  - {course.course_code}: NOT AVAILABLE (filtered out)")

    # --- Step 4: prerequisite constraints with chains ---
    graph = build_prereq_graph(courses)
    added_prereqs = []  # store tuples of (course_code, prereq_code)

    for c in courses:
        if not c.prerequisites:
            continue

        # Skip complex logical prerequisites for now
        prereq_text = c.prerequisites.strip()
        if any(op in prereq_text for op in ['&&', '||', '!', 'NOW']):
            # Skip complex logical expressions - they need more sophisticated parsing
            # This allows courses like IB111 and IB113 to be considered without constraint conflicts
            continue

        # all prereqs (direct and indirect)
        all_prereqs = get_all_prereqs(c.course_code, graph)

        for prereq_code in all_prereqs:
            # skip if already completed
            if prereq_code in completed_courses:
                continue

            prereq_course = next((pc for pc in courses if pc.course_code == prereq_code), None)
            if prereq_course:
                # enforce: x_c <= x_prereq
                prob += x[c.id] <= x[prereq_course.id]
                added_prereqs.append((c.course_code, prereq_code))

    # After building constraints, you can log or print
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


def enhanced_recommendation(depth_categories, breadth_categories, max_credits=30,
                            depth_ratio=0.7, max_depth_cats=4,
                            study_type=None, fields_of_study=None, completed_courses=None,
                            category_target_texts=None, semantic_priority_mode="additive",
                            semantic_threshold=0.7):
    """
    Enhanced recommendation system with semantic similarity.

    Args:
        depth_categories: List of categories for depth specialization
        breadth_categories: List of categories for breadth
        max_credits: Maximum credits to allocate
        depth_ratio: Ratio of credits for depth vs breadth
        max_depth_cats: Maximum number of depth categories
        study_type: Filter by study type
        fields_of_study: Filter by fields of study
        completed_courses: Set of completed course codes
        category_target_texts: Dict mapping category names to target text descriptions
                              e.g., {"Programming and Languages": "Programming in C"}
        semantic_priority_mode: How to prioritize high-similarity courses
            - "additive": Add semantic bonus to score (default)
            - "marginal": Multiply marginal gain by semantic similarity
            - "mandatory": Force high-similarity courses to be selected
        semantic_threshold: Minimum similarity to consider course "high-similarity" (default: 0.7)

    Returns:
        List of recommended courses
    """
    # Step 1: Compute weighted targets
    targets = compute_targets(depth_categories, breadth_categories, max_credits,
                              depth_ratio, max_depth_cats)

    # Step 2: Prepare category target texts for semantic similarity
    if category_target_texts:
        print("Category target texts for semantic similarity:")
        for category, text in category_target_texts.items():
            if text and text.strip():
                print(f"  {category}: '{text.strip()}'")

    # Step 3: Optimize course selection with semantic similarity
    chosen = knapsack_recommendation(
        current_credits={cat: 0 for cat in targets},  # Assume no prior credits
        desired_targets=targets,
        max_credits=max_credits,
        study_type=study_type,
        fields_of_study=fields_of_study,
        completed_courses=completed_courses,
        category_target_texts=category_target_texts,
        semantic_priority_mode=semantic_priority_mode,
        semantic_threshold=semantic_threshold
    )

    return chosen, targets


if __name__ == "__main__":
    depth = ["Programming & Languages",
             "Human-Computer Interaction & Graphic Design",
             "Networks & Security"]
    breadth = ["Research & Academic", "Information & Society"]

    print("=== Basic Recommendation (without semantic similarity) ===")
    # Test basic functionality first
    targets = compute_targets(depth, breadth, max_credits=30, depth_ratio=0.7)
    current_credits = {cat: 0 for cat in targets}

    try:
        chosen = knapsack_recommendation(
            current_credits=current_credits,
            desired_targets=targets,
            max_credits=30,
            study_type="magisterský navazující"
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
        "Programming & Languages": "Programming in Python",
        "Networks & Security": "Network security and cryptography",
        "Human-Computer Interaction & Graphic Design": "User interface design and usability"
    }

    # Test all three semantic priority modes
    modes = [
        ("additive", "Additive Semantic Bonus"),
        ("marginal", "Marginal Gain Scaling"),
        ("mandatory", "Mandatory High-Similarity Courses")
    ]

    for mode, description in modes:
        print(f"\n--- {description} Mode ---")
        try:
            chosen, targets = enhanced_recommendation(
                depth_categories=depth,
                breadth_categories=breadth,
                max_credits=30,
                depth_ratio=0.7,
                study_type="magisterský navazující",
                category_target_texts=category_target_texts,
                semantic_priority_mode=mode,
                semantic_threshold=0.6  # Lower threshold for demonstration
            )

            print(f"\nTargets: {targets}")
            print(f"\nChosen courses ({len(chosen)} total):")
            for course in chosen:
                print(f"- {course.course_code}: {course.course_name} ({course.credits} ECTS, {course.category})")

            print(f"\nTotal credits: {sum(c.credits or 0 for c in chosen)}")
        except Exception as e:
            print(f"Error in {description.lower()}: {e}")
