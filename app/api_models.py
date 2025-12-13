from typing import Optional, List, Dict, Union

from pydantic import BaseModel

class CourseResponse(BaseModel):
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
    query: str
    faculty: Optional[str] = None
    semester: Optional[str] = None
    min_credits: Optional[int] = None
    max_credits: Optional[int] = None

# T-shape analysis models
class SubjectData(BaseModel):
    name: str
    description: Optional[str] = None
    credits: int

class TShapeRequest(BaseModel):
    subjects: List[SubjectData]
    faculty_filter: Optional[str] = None
    min_percentage: Optional[float] = None  # None means use dynamic threshold
    completed_courses: Optional[List[str]] = None  # List of course codes

class CategoryInfo(BaseModel):
    name: str
    percentage: float
    credits: int
    is_depth: bool

class TShapeResponse(BaseModel):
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

# Simple recommendation models
class RecommendationRequest(BaseModel):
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
    recommended_courses: List[CourseResponse]
    targets: Dict[str, int]
    total_credits: int
    total_recommended_credits: int
    depth_categories: List[str]
    breadth_categories: List[str]
    max_credits: int

class SemanticScore(BaseModel):
    tshape_score: float
    custom_score: float
    enhanced_score: float
    semantic_score: float
    hybrid_score: float

# Role templates models
class RoleCategory(BaseModel):
    name: str
    description: str

class RoleTemplates(BaseModel):
    role: str
    depth_categories: List[RoleCategory]
    breadth_categories: List[RoleCategory]

class FeedbackCreate(BaseModel):
    text: str

class FeedbackResponse(BaseModel):
    id: int
    text: str
    created_at: str
    updated_at: str

    class Config:
        from_attributes = True

class TaskStatusResponse(BaseModel):
    task_id: str
    status: str  # "pending", "running", "completed", "failed"
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    result: Optional[RecommendationResponse] = None

class TaskCreateResponse(BaseModel):
    task_id: str
    status: str
    message: str
