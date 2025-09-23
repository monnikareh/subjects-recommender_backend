import os
import sys

# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from app.subjects_update.db.database import get_courses_from_database
import pulp
from collections import defaultdict

def filter_and_score_courses(
    courses, current_credits, desired_targets,
    study_type=None, fields_of_study=None,
    completed_courses=None
):
    """
    Filter and score courses based on availability, study_type, fields_of_study,
    prerequisites, and marginal gain towards targets.
    """
    if completed_courses is None:
        completed_courses = set()

    filtered_courses = []
    scores = {}

    for c in courses:
        if c.course_code in completed_courses:
            continue

        # reset score for this course
        score = 0

        if c.category not in desired_targets:
            matched = False
            if c.keywords:
                course_keywords = {kw.strip().lower() for kw in c.keywords.split(",")}
                categories_keywords = [
                    kw.strip().lower()
                    for part in c.keywords.split("&")
                    for kw in part.split()
                    if kw.strip()
                ]
                matched = any(cat.lower() in course_keywords for cat in categories_keywords)
                if matched:
                    score += 0.5  # soft bonus for keyword match

        if c.is_offered != "Ano":
            continue

        # Skip courses with 0 or None credits
        if not c.credits or c.credits <= 0:
            continue

        # Study type filtering - only filter if course has study_type and it doesn't match
        if study_type and c.study_type:
            allowed_types = {s.strip().lower() for s in c.study_type.split(",")}
            if study_type.lower() not in allowed_types:
                continue

        # Fields of study filtering
        if fields_of_study and c.fields_of_study:
            allowed_fields = {s.strip() for s in c.fields_of_study.split(",")}
            if not (set(fields_of_study) & allowed_fields):
                continue

        # --- Scoring (objective contribution) ---
        cat = c.category
        need = max(0, desired_targets.get(cat, 0) - current_credits.get(cat, 0))
        marginal_gain = min(c.credits or 0, need)

        score += marginal_gain if marginal_gain > 0 else 0.1

        # Bonus for matching study_type
        if study_type and c.study_type and study_type.lower() in c.study_type.lower():
            score += 0.5

        # Bonus for matching fields_of_study
        if fields_of_study and c.fields_of_study:
            if set(fields_of_study) & {s.strip() for s in c.fields_of_study.split(",")}:
                score += 0.5

        scores[c.id] = score
        filtered_courses.append(c)

    return filtered_courses, scores


def compute_targets(depth_categories, breadth_categories, max_credits,
                    max_depth_cats=4):
    """Allocate credits where depth categories always get more than breadth, based on position."""
    # Limit depth categories
    depth_cats = depth_categories[:max_depth_cats]
    
    # Create combined list: all depth categories first, then all breadth categories
    all_categories = depth_cats + breadth_categories
    
    # Create weights where depth categories get higher base weights than breadth
    # Use a more balanced approach with larger weight differences
    depth_count = len(depth_cats)
    breadth_count = len(breadth_categories)
    
    # Create weights with larger gaps between depth and breadth
    # Depth categories get weights: 10, 8, 6, ... (if 3 depth categories)
    # Breadth categories get weights: 4, 2, ... (if 2 breadth categories)
    weights = []
    
    # Depth categories get higher weights (10, 8, 6, ...)
    for i in range(depth_count):
        weights.append(10 - i * 2)  # 10, 8, 6, 4, 2, ...
    
    # Breadth categories get lower weights (4, 2, ...)
    for i in range(breadth_count):
        weights.append(4 - i * 2)  # 4, 2, 0, -2, ... but we'll ensure minimum
    
    # Ensure all weights are positive and at least 1
    min_weight = min(weights) if weights else 1
    if min_weight < 1:
        weights = [w - min_weight + 1 for w in weights]
    
    # Allocate credits proportionally
    total_weight = sum(weights)
    alloc = {}
    
    for cat, weight in zip(all_categories, weights):
        alloc[cat] = int(max_credits * (weight / total_weight))
    
    # Ensure every category gets at least 2 credits (more reasonable minimum)
    for cat in all_categories:
        if alloc[cat] < 2:
            alloc[cat] = 2
    
    # Adjust if we exceeded max_credits due to minimum guarantees
    total_allocated = sum(alloc.values())
    if total_allocated > max_credits:
        # Proportionally reduce all allocations while maintaining minimums
        remaining_credits = max_credits - len(all_categories) * 2  # Reserve 2 per category
        if remaining_credits > 0:
            # Redistribute remaining credits proportionally
            total_weight = sum(weights)
            for cat, weight in zip(all_categories, weights):
                additional = int(remaining_credits * (weight / total_weight))
                alloc[cat] = 2 + additional
        else:
            # If not enough credits, give minimum to all
            for cat in all_categories:
                alloc[cat] = 2
    
    return alloc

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


def knapsack_recommendation(current_credits, desired_targets, max_credits,
                            study_type=None, fields_of_study=None, completed_courses=None):
    courses = get_courses_from_database(faculty='FI')
    completed_courses = completed_courses or set()

    # --- Step 1: filter + score ---
    courses, values = filter_and_score_courses(
        courses, current_credits, desired_targets,
        study_type=study_type,
        fields_of_study=fields_of_study,
        completed_courses=completed_courses
    )

    prob = pulp.LpProblem("course_selection", pulp.LpMaximize)
    x = {c.id: pulp.LpVariable(f"x_{c.id}", cat="Binary") for c in courses}

    # --- Step 2: objective ---
    prob += pulp.lpSum(values[c.id] * x[c.id] for c in courses)

    # --- Step 3: credit budget ---
    # Calculate total already earned credits
    total_already_earned = sum(current_credits.values())
    remaining_budget = max_credits - total_already_earned
    prob += pulp.lpSum((c.credits or 0) * x[c.id] for c in courses) <= remaining_budget

    # --- Step 4: prerequisite constraints with chains ---
    graph = build_prereq_graph(courses)
    added_prereqs = []  # store tuples of (course_code, prereq_code)

    for c in courses:
        if not c.prerequisites:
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

    # --- Step 5: Category usage constraints - ensure every category is used ---
    # Group courses by category
    courses_by_category = {}
    for c in courses:
        if c.category not in courses_by_category:
            courses_by_category[c.category] = []
        courses_by_category[c.category].append(c)

    # Add constraint: at least one course from each target category (if available)
    for category in desired_targets.keys():
        if category in courses_by_category and courses_by_category[category]:
            # At least one course from this category must be selected
            prob += pulp.lpSum(x[c.id] for c in courses_by_category[category]) >= 1
        else:
            print(f"Warning: No courses available in category '{category}' - skipping constraint")

    # Add constraint: maximum credits per category (respect target limits)
    for category in desired_targets.keys():
        if category in courses_by_category and courses_by_category[category]:
            target_credits = desired_targets[category]
            already_earned = current_credits.get(category, 0)
            remaining_target = max(0, target_credits - already_earned)
            # Sum of credits for courses in this category should not exceed remaining target
            if remaining_target > 0:
                prob += pulp.lpSum((c.credits or 0) * x[c.id] for c in courses_by_category[category]) <= remaining_target

    # After building constraints, you can log or print
    if added_prereqs:
        print(f"Added {len(added_prereqs)} prerequisite constraints:")
        for course, prereq in added_prereqs:
            print(f"  - {course} requires {prereq}")
    else:
        print("No prerequisite constraints were added.")

    print(f"Added category usage constraints for {len(desired_targets)} categories")
    
    # Debug: Show category constraints
    print("\n=== Category Constraints ===")
    for category in desired_targets.keys():
        if category in courses_by_category and courses_by_category[category]:
            target_credits = desired_targets[category]
            already_earned = current_credits.get(category, 0)
            remaining_target = max(0, target_credits - already_earned)
            print(f"{category}: target={target_credits}, earned={already_earned}, remaining={remaining_target}")
    print()

    # --- Step 6: solve ---
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    chosen = [c for c in courses if pulp.value(x[c.id]) == 1]
    return chosen

if __name__ == "__main__":
    depth = ["Information & Society",
             "Human-Computer Interaction & Graphic Design",
             "Networks & Security"]
    breadth = ["Algorithms & Theory & Logic", "Machine Learning & AI"]

    # Step 1: Compute weighted targets
    targets = compute_targets(depth, breadth, max_credits=35)

    current_credits = {"Information & Society": 8, "Human-Computer Interaction & Graphic Design": 8, "Algorithms & Theory & Logic": 0, "Machine Learning & AI": 0}

    print("=== Credit Distribution ===")
    print(f"Total credits to distribute: 35")
    print(f"Depth categories: {depth}")
    print(f"Breadth categories: {breadth}")
    print(f"Target credits per category: {targets}")
    print(f"Current credits: {current_credits}")
    print(f"Total already earned: {sum(current_credits.values())}")
    print(f"Remaining budget: {35 - sum(current_credits.values())}")
    print()

    # Step 2: Optimize course selection
    chosen = knapsack_recommendation(current_credits, targets, 35)

    print("\n=== Selected Courses ===")
    if chosen:
        # Group chosen courses by category
        chosen_by_category = {}
        total_credits = 0
        for course in chosen:
            if course.category not in chosen_by_category:
                chosen_by_category[course.category] = []
            chosen_by_category[course.category].append(course)
            total_credits += course.credits or 0

        for category in targets.keys():
            if category in chosen_by_category:
                category_credits = sum(c.credits or 0 for c in chosen_by_category[category])
                print(f"\n{category} ({category_credits} credits):")
                for course in chosen_by_category[category]:
                    print(f"  - {course.course_code}: {course.course_name} ({course.credits} ECTS)")
            else:
                print(f"\n{category}: No courses selected (constraint may be infeasible)")

        print(f"\nTotal selected courses: {len(chosen)}")
        print(f"Total credits: {total_credits}")
    else:
        print("No courses selected - the problem may be infeasible with current constraints")
