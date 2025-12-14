from typing import Optional, List, Dict, Union

from pydantic import BaseModel

class CourseResponse(BaseModel):
    """
    Response model for course information.
    
    Contains all course details including basic information, management details,
    prerequisites, study information, evaluation methods, and statistics.
    """
    id: int
    course_code: str
    course_code_without_faculty: Optional[str]
    faculty: Optional[str]
    course_name: str
    course_name_en: Optional[str]
    course_name_en_short: Optional[str]
    teaching_language: Optional[str]
    semester: Optional[str]
    credits: Optional[int]
    credits_count: Optional[int]
    credits_study: Optional[str]
    completion: Optional[str]

    # Course management
    guarantor: Optional[str]
    guarantor_department: Optional[str]
    faculty_inclusion: Optional[str]
    supplier_workplace: Optional[str]
    contact_person: Optional[str]
    teachers: Optional[str]
    teacher_info: Optional[str]
    semester_count: Optional[str]

    # Prerequisites and requirements
    prerequisites: Optional[str]
    prerequisites_text: Optional[str]
    prerequisites_text_en: Optional[str]
    max_limit: Optional[str]
    max_limit_notes: Optional[str]

    # Study information
    fields_of_study: Optional[str]
    study_form: Optional[str]
    study_type: Optional[str]

    # Course scope and schedule
    scope_1: Optional[str]
    scope: Optional[str]
    schedule: Optional[str]
    schedule_notes: Optional[str]
    is_listed: Optional[str]
    is_offered: Optional[str]
    schedule_details: Optional[str]
    availability: Optional[str]

    # Course attributes and goals
    attributes: Optional[str]
    attribute_abbreviation: Optional[str]
    goals: Optional[str]
    goals_en: Optional[str]
    outline: Optional[str]
    outline_en: Optional[str]

    # Evaluation and teaching methods
    evaluation_methods: Optional[str]
    evaluation_methods_en: Optional[str]
    teaching_methods: Optional[str]
    teaching_methods_en: Optional[str]
    learning_outcomes: Optional[str]
    learning_outcomes_en: Optional[str]

    # Additional information
    syllabus: Optional[str]
    offer_outside_fields: Optional[str]
    notes: Optional[str]
    follow_up: Optional[str]

    # Registration and enrollment statistics
    registered_count: Optional[int]
    registered_only_count: Optional[int]
    enrolled_count: Optional[int]
    enrolled_form_count: Optional[int]
    enrolled_only_count: Optional[int]
    successful_count: Optional[int]
    recognized_count: Optional[int]
    average_grade: Optional[float]

    # Grade distribution
    grade_a_count: Optional[int]
    grade_b_count: Optional[int]
    grade_c_count: Optional[int]
    grade_d_count: Optional[int]
    grade_e_count: Optional[int]
    grade_f_count: Optional[int]
    grade_p_count: Optional[int]
    grade_n_count: Optional[int]
    grade_m_count: Optional[int]
    grade_z_count: Optional[int]

    # Additional statistics
    exam_count: Optional[int]
    semester_group_enrolled: Optional[int]
    math_faculty_registered: Optional[int]
    math_faculty_enrolled: Optional[int]
    math_faculty_successful: Optional[int]
    foreign_faculty_registered: Optional[int]
    foreign_faculty_enrolled: Optional[int]
    foreign_faculty_successful: Optional[int]
    faculty_registered: Optional[int]
    faculty_enrolled: Optional[int]
    faculty_successful: Optional[int]
    mo_successful: Optional[int]
    co_successful: Optional[int]
    category: Optional[str]
    keywords: Optional[str]

    # Additional metadata
    survey_cancelled: Optional[str]
    gender_publication: Optional[str]

    class Config:
        from_attributes = True

class CourseSearch(BaseModel):
    """
    Request model for searching courses.
    
    Attributes:
        query: Search query text to match against course names and descriptions
        faculty: Optional faculty filter
        semester: Optional semester filter
        min_credits: Optional minimum credits filter
        max_credits: Optional maximum credits filter
    """
    query: str
    faculty: Optional[str] = None
    semester: Optional[str] = None
    min_credits: Optional[int] = None
    max_credits: Optional[int] = None

# T-shape analysis models
class SubjectData(BaseModel):
    """
    Model representing a subject/course for T-shape analysis.
    
    Attributes:
        name: Subject name or course code
        description: Optional description of the subject
        credits: Number of credits for this subject
    """
    name: str
    description: Optional[str] = None
    credits: int

class TShapeRequest(BaseModel):
    """
    Request model for T-shape profile analysis.
    
    Attributes:
        subjects: List of subjects to analyze
        faculty_filter: Optional faculty code to filter courses used for categorization
        min_percentage: Optional minimum percentage threshold for depth categories.
                       If None, a dynamic threshold is calculated.
        completed_courses: Optional list of course codes to include in the analysis
    """
    subjects: List[SubjectData]
    faculty_filter: Optional[str] = None
    min_percentage: Optional[float] = None  # None means use dynamic threshold
    completed_courses: Optional[List[str]] = None  # List of course codes

class CategoryInfo(BaseModel):
    """
    Information about a course category in T-shape analysis.
    
    Attributes:
        name: Category name
        percentage: Percentage of total credits in this category
        credits: Total credits in this category
        is_depth: Whether this is a depth (specialization) category
    """
    name: str
    percentage: float
    credits: int
    is_depth: bool

class TShapeResponse(BaseModel):
    """
    Response model for T-shape profile analysis results.
    
    Attributes:
        depth: Total credits in depth (specialization) categories
        breadth: Number of breadth (general knowledge) categories
        depth_categories: List of category names classified as depth
        breadth_categories: List of category names classified as breadth
        category_percentages: Dictionary mapping category names to their percentage of total credits
        all_categories: List of all categories with detailed information
        threshold_used: The percentage threshold used to determine depth categories
        matched_subjects: Number of subjects successfully matched to database courses
        unmatched_subjects: Number of subjects not found in database
        total_subjects: Total number of subjects analyzed
        total_credits: Total credits across all subjects
        database_courses_used: Number of database courses used for categorization
    """
    depth: float
    breadth: int
    depth_categories: List[str]
    breadth_categories: List[str]
    category_percentages: Dict[str, float]
    all_categories: List[CategoryInfo]
    threshold_used: float
    matched_subjects: int
    unmatched_subjects: int
    total_subjects: int
    total_credits: int
    database_courses_used: int

# Recommendation models
class RecommendationRequest(BaseModel):
    """
    Request model for course recommendations.
    
    Supports both traditional category-based and sentence-based approaches.
    Can use depth_categories/breadth_categories (exact names) or
    depth_sentences/breadth_sentences (natural language descriptions).
    
    Attributes:
        depth_categories: List of exact category names for specialization areas
        breadth_categories: List of exact category names for general knowledge areas
        depth_sentences: Natural language descriptions of depth interests (list or dict with indices)
        breadth_sentences: Natural language descriptions of breadth interests (list or dict with indices)
        current_credits: Dictionary mapping category names to current credit counts
        max_credits: Maximum total credits to recommend (default: 30)
        max_depth_cats: Maximum number of depth categories (default: 4)
        study_type: Optional study type filter (e.g., "bakalářský", "magisterský")
        fields_of_study: Optional list of field of study codes to filter courses
        completed_courses: Optional list of course codes to exclude from recommendations
        faculty: Optional faculty code to filter courses
        category_target_texts: Optional dictionary of category-specific semantic filters
        semantic_mode: Semantic matching mode - "mandatory" or "marginal" (default: "mandatory")
        semantic_threshold: Minimum similarity threshold for semantic matching (default: 0.6)
    """
    depth_categories: Optional[List[str]] = None
    breadth_categories: Optional[List[str]] = None
    depth_sentences: Optional[Union[List[str], Dict[int, str]]] = None
    breadth_sentences: Optional[Union[List[str], Dict[int, str]]] = None
    current_credits: Optional[Dict[str, int]] = None
    max_credits: int = 30
    max_depth_cats: int = 4
    study_type: Optional[str] = None
    fields_of_study: Optional[List[str]] = None
    completed_courses: Optional[List[str]] = None
    faculty: Optional[str] = None
    category_target_texts: Optional[Dict[str, str]] = None
    semantic_mode: Optional[str] = "mandatory"
    semantic_threshold: Optional[float] = 0.6

class RecommendationResponse(BaseModel):
    """
    Response model for course recommendations.
    
    Attributes:
        recommended_courses: List of recommended courses sorted by relevance
        targets: Dictionary mapping category names to target credit amounts
        total_credits: Maximum credits requested
        total_recommended_credits: Total credits in recommended courses
        depth_categories: List of depth category names used
        breadth_categories: List of breadth category names used
        max_credits: Maximum credits constraint
    """
    recommended_courses: List[CourseResponse]
    targets: Dict[str, int]
    total_credits: int
    total_recommended_credits: int
    depth_categories: List[str]
    breadth_categories: List[str]
    max_credits: int

class SemanticScore(BaseModel):
    """
    Model for semantic similarity scores.
    
    Attributes:
        tshape_score: Score based on T-shape matching
        custom_score: Custom scoring component
        enhanced_score: Enhanced scoring with additional factors
        semantic_score: Pure semantic similarity score
        hybrid_score: Combined hybrid score
    """
    tshape_score: float
    custom_score: float
    enhanced_score: float
    semantic_score: float
    hybrid_score: float

class RoleCategory(BaseModel):
    """
    Model representing a category within a role template.
    
    Attributes:
        name: Category name
        description: Description of what this category represents
    """
    name: str
    description: str

class RoleTemplates(BaseModel):
    """
    Model representing a role template with T-shape categories.
    
    Attributes:
        role: Role name (e.g., "software_engineer", "data_scientist")
        depth_categories: List of depth (specialization) categories for this role
        breadth_categories: List of breadth (general knowledge) categories for this role
    """
    role: str
    depth_categories: List[RoleCategory]
    breadth_categories: List[RoleCategory]

class FeedbackCreate(BaseModel):
    """
    Request model for creating feedback.
    
    Attributes:
        text: The feedback text content
    """
    text: str

class FeedbackResponse(BaseModel):
    """
    Response model for feedback entries.
    
    Attributes:
        id: Unique feedback identifier
        text: The feedback text content
        created_at: ISO format timestamp when feedback was created
        updated_at: ISO format timestamp when feedback was last updated
    """
    id: int
    text: str
    created_at: str
    updated_at: str

    class Config:
        from_attributes = True

class TaskStatusResponse(BaseModel):
    """
    Response model for task status information.
    
    Attributes:
        task_id: Unique task identifier
        status: Task status - one of "pending", "running", "completed", "failed"
        created_at: ISO format timestamp when task was created
        started_at: ISO format timestamp when task started (None if not started)
        completed_at: ISO format timestamp when task completed (None if not completed)
        error: Error message if task failed (None if successful)
        result: Task result (e.g., RecommendationResponse) if completed successfully
    """
    task_id: str
    status: str  # "pending", "running", "completed", "failed"
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    result: Optional[RecommendationResponse] = None

class TaskCreateResponse(BaseModel):
    """
    Response model for task creation.
    
    Attributes:
        task_id: Unique task identifier
        status: Initial task status (typically "pending")
        message: Human-readable message about task creation
    """
    task_id: str
    status: str
    message: str
