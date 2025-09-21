from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List, Optional, Dict
from contextlib import asynccontextmanager
from pydantic import BaseModel
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
import atexit
import os
import time
from pathlib import Path


from app.logger_definition import logger
from app.subjects_update.db.database import SessionLocal, get_courses_from_database
from app.subjects_update.db.models import Course
from app.subjects_update.update_subjects import update_subjects
# Import T-shape functions
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 't-shape_generator'))

# Import simple recommender functions
from app.recommender.simple_recommender import (
    compute_targets, 
    knapsack_recommendation
)

# Import hybrid recommender functions
from app.recommender.llm_recommender import (
    tshape_knapsack_hybrid
)


# Pydantic models for API responses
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
    all_categories: List[CategoryInfo]  # New field with detailed category info
    threshold_used: float  # The actual threshold used for depth categorization
    matched_subjects: int
    unmatched_subjects: int
    total_subjects: int
    total_credits: int
    database_courses_used: int

# Simple recommendation models
class RecommendationRequest(BaseModel):
    depth_categories: List[str]
    breadth_categories: List[str]
    current_credits: Optional[Dict[str, int]] = None
    max_credits: int = 30
    depth_ratio: float = 0.7
    max_depth_cats: int = 4
    study_type: Optional[str] = None
    fields_of_study: Optional[List[str]] = None
    completed_courses: Optional[List[str]] = None
    faculty: Optional[str] = "FI"

class RecommendationResponse(BaseModel):
    recommended_courses: List[CourseResponse]
    targets: Dict[str, int]
    total_credits: int
    total_recommended_credits: int
    depth_categories: List[str]
    breadth_categories: List[str]
    depth_ratio: float
    max_credits: int

# Hybrid recommendation models
class HybridRecommendationRequest(BaseModel):
    depth_categories: List[str]
    breadth_categories: List[str]
    current_credits: Optional[Dict[str, int]] = None
    max_credits: int = 30
    study_type: Optional[str] = None
    fields_of_study: Optional[List[str]] = None
    completed_courses: Optional[List[str]] = None
    faculty: Optional[str] = "FI"
    semantic_interests: Optional[List[str]] = None
    custom_categories: Optional[Dict[str, str]] = None
    enhanced_categories: Optional[Dict[str, str]] = None  # Enhanced existing categories
    hybrid_alpha: float = 0.7  # Weight for T-shape score
    hybrid_beta: float = 0.3   # Weight for semantic similarity
    fast_mode: bool = False
    use_cache: bool = True

class SemanticScore(BaseModel):
    tshape_score: float
    custom_score: float
    enhanced_score: float
    semantic_score: float
    hybrid_score: float

class HybridRecommendationResponse(BaseModel):
    recommended_courses: List[CourseResponse]
    score_map: Dict[int, float]
    semantic_scores: Dict[int, SemanticScore]
    filtered_count: int
    total_candidates: int
    depth_categories: List[str]
    breadth_categories: List[str]
    semantic_interests: Optional[List[str]] = None
    custom_categories: Optional[Dict[str, str]] = None
    enhanced_categories: Optional[Dict[str, str]] = None
    hybrid_alpha: float
    hybrid_beta: float

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # Startup
    if not scheduler.running:
        # scheduler.start()
        logger.info("Scheduler started successfully")
    
    yield
    
    # Shutdown
    if scheduler.running:
        scheduler.shutdown()
        logger.info("Scheduler shut down successfully")

# FastAPI app instance
app = FastAPI(
    title="Subjects Recommender API",
    description="API for managing and searching university courses",
    version="1.0.0",
    lifespan=lifespan
)

# Initialize scheduler
scheduler = BackgroundScheduler()

def update_subjects_job():
    """Scheduled job to update subjects data"""
    try:
        logger.info("Starting scheduled update-subjects job")
        update_subjects()
        logger.info("Scheduled update-subjects job completed successfully")
    except Exception as e:
        logger.error(f"Scheduled update-subjects job failed: {e}")

def cleanup_outputs_job():
    """Scheduled job to clean old files from outputs folder"""
    try:
        logger.info("Starting scheduled cleanup job for outputs folder")
        
        # Path to outputs folder
        outputs_path = Path("app/subjects_update/subject_generator/prezentator_outputs")
        
        if not outputs_path.exists():
            logger.warning("Outputs folder does not exist, skipping cleanup")
            return
        
        # Calculate cutoff time (30 days ago)
        cutoff_time = time.time() - (30 * 24 * 60 * 60)  # 30 days in seconds
        
        total_files_removed = 0
        total_size_freed = 0
        
        # Walk through all subdirectories
        for root, dirs, files in os.walk(outputs_path):
            for file in files:
                file_path = Path(root) / file
                try:
                    # Get file modification time
                    file_mtime = file_path.stat().st_mtime
                    
                    # If file is older than cutoff time, remove it
                    if file_mtime < cutoff_time:
                        file_size = file_path.stat().st_size
                        file_path.unlink()  # Remove the file
                        total_files_removed += 1
                        total_size_freed += file_size
                        logger.debug(f"Removed old file: {file_path}")
                        
                except (OSError, PermissionError) as e:
                    logger.warning(f"Could not remove file {file_path}: {e}")
        
        logger.info(f"Cleanup completed: removed {total_files_removed} files, freed {total_size_freed / (1024*1024):.2f} MB")
        
    except Exception as e:
        logger.error(f"Scheduled cleanup job failed: {e}")

# Schedule the update-subjects job to run daily at 4 AM
scheduler.add_job(
    func=update_subjects_job,
    trigger=CronTrigger(hour=4, minute=0),
    id="update_subjects_daily",
    name="Update subjects data daily at 4 AM",
    replace_existing=True
)

# Schedule the cleanup job to run weekly on Sunday at 2 AM
scheduler.add_job(
    func=cleanup_outputs_job,
    trigger=CronTrigger(day_of_week="sun", hour=2, minute=0),
    id="cleanup_outputs_weekly",
    name="Clean old files from outputs folder weekly on Sunday at 2 AM",
    replace_existing=True
)
atexit.register(lambda: scheduler.shutdown())

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dependency to get database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/scheduler/status")
async def get_scheduler_status():
    """Get scheduler status and job information"""
    jobs = []
    for job in scheduler.get_jobs():
        jobs.append({
            "id": job.id,
            "name": job.name,
            "next_run_time": str(job.next_run_time),
            "trigger": str(job.trigger)
        })
    
    return {
        "scheduler_running": scheduler.running,
        "total_jobs": len(jobs),
        "jobs": jobs
    }

@app.post("/scheduler/trigger-update")
async def trigger_update_manually():
    """Manually trigger the update-subjects job"""
    try:
        # Run the job immediately
        update_subjects_job()
        return {"message": "Update job triggered successfully", "status": "running"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to trigger update job: {str(e)}")

@app.post("/scheduler/trigger-cleanup")
async def trigger_cleanup_manually():
    """Manually trigger the cleanup job for outputs folder"""
    try:
        # Run the job immediately
        cleanup_outputs_job()
        return {"message": "Cleanup job triggered successfully", "status": "running"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to trigger cleanup job: {str(e)}")

@app.post("/tshape/analyze", response_model=TShapeResponse)
async def analyze_tshape(request: TShapeRequest, db: Session = Depends(get_db)):
    """
    Analyze T-shape profile from a list of subjects.
    
    This endpoint takes a list of subjects with their credits and analyzes
    the T-shape profile by categorizing subjects using the database categories.
    """
    try:
        # Import T-shape functions dynamically
        import tshape_database
        
        # Load courses from database
        logger.info("Loading courses from database for T-shape analysis")
        
        # Apply faculty filter if provided
        if request.faculty_filter:
            database_courses = get_courses_from_database(request.faculty_filter)
        else:
            database_courses = get_courses_from_database()
        if not database_courses:
                raise HTTPException(status_code=500, detail="No courses found in database")

        import pandas as pd
        subjects_data = []
        for subject in request.subjects:
            subjects_data.append({
                'Subject': subject.name,
                'Description': subject.description or '',
                'Credits': subject.credits
            })
        
        subjects_df = pd.DataFrame(subjects_data)
        
        if subjects_df.empty:
            raise HTTPException(status_code=400, detail="No subjects provided for analysis")
        
        logger.info(f"Starting database-based categorization for {len(subjects_df)} subjects")
        subjects_df = tshape_database.categorize_subjects_from_database(subjects_df, database_courses)
        
        depth, breadth, depth_categories, breadth_categories, category_percentages, threshold_used = tshape_database.compute_tshape(
            subjects_df, 
            min_percentage=request.min_percentage  # None will trigger dynamic calculation
        )
        
        # Convert category_percentages to regular dict for JSON serialization
        if hasattr(category_percentages, 'to_dict'):
            category_percentages_dict = category_percentages.to_dict()
        else:
            category_percentages_dict = dict(category_percentages)
        
        # Calculate detailed category information for hierarchical T-shape
        category_credits = subjects_df.groupby('Category')['Credits'].sum()
        total_credits = subjects_df['Credits'].sum()
        
        # Create detailed category info sorted by percentage (descending)
        all_categories = []
        for category in category_credits.index:
            credits = int(category_credits[category])
            percentage = float(credits / total_credits) if total_credits > 0 else 0.0
            is_depth = category in depth_categories
            
            all_categories.append(CategoryInfo(
                name=category,
                percentage=percentage,
                credits=credits,
                is_depth=is_depth
            ))
        
        # Sort categories by percentage (descending) for hierarchical visualization
        all_categories.sort(key=lambda x: x.percentage, reverse=True)
        
        # Calculate statistics
        matched_subjects = subjects_df['Matched_Course_Code'].notna().sum()
        unmatched_subjects = subjects_df['Matched_Course_Code'].isna().sum()
        total_subjects = len(subjects_df)
        
        logger.info(f"T-shape analysis completed: depth={depth}, breadth={breadth}")
        logger.info(f"Matched subjects: {matched_subjects}/{total_subjects}")
        logger.info(f"Categories found: {len(all_categories)}")
        
        return TShapeResponse(
            depth=float(depth),
            breadth=int(breadth),
            depth_categories=list(depth_categories),
            breadth_categories=list(breadth_categories),
            category_percentages=category_percentages_dict,
            all_categories=all_categories,
            threshold_used=float(threshold_used),
            matched_subjects=int(matched_subjects),
            unmatched_subjects=int(unmatched_subjects),
            total_subjects=int(total_subjects),
            total_credits=int(total_credits),
            database_courses_used=len(database_courses)
        )
        
    except Exception as e:
        logger.error(f"T-shape analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"T-shape analysis failed: {str(e)}")

@app.post("/recommendations/simple", response_model=RecommendationResponse)
async def get_simple_recommendations(request: RecommendationRequest, db: Session = Depends(get_db)):
    """
    Get course recommendations using the simple knapsack-based recommender.
    
    This endpoint uses a T-shape approach to recommend courses based on:
    - Depth categories (areas of specialization)
    - Breadth categories (areas of general knowledge)
    - Current credits in each category
    - Study type and field preferences
    - Prerequisites and completed courses
    """
    try:
        logger.info(f"Starting simple recommendation for {len(request.depth_categories)} depth and {len(request.breadth_categories)} breadth categories")
        
        # Set default current credits if not provided
        current_credits = request.current_credits or {}
        
        # Compute target credits for each category
        targets = compute_targets(
            depth_categories=request.depth_categories,
            breadth_categories=request.breadth_categories,
            max_credits=request.max_credits,
            depth_ratio=request.depth_ratio,
            max_depth_cats=request.max_depth_cats
        )
        
        # Convert completed courses to set
        completed_courses = set(request.completed_courses) if request.completed_courses else set()
        
        # Get recommendations using knapsack optimization
        recommended_courses = knapsack_recommendation(
            current_credits=current_credits,
            desired_targets=targets,
            max_credits=request.max_credits,
            study_type=request.study_type,
            fields_of_study=request.fields_of_study,
            completed_courses=completed_courses
        )
        
        # Calculate total recommended credits
        total_recommended_credits = sum(course.credits or 0 for course in recommended_courses)
        
        logger.info(f"Generated {len(recommended_courses)} course recommendations with {total_recommended_credits} total credits")
        
        return RecommendationResponse(
            recommended_courses=recommended_courses,
            targets=targets,
            total_credits=request.max_credits,
            total_recommended_credits=total_recommended_credits,
            depth_categories=request.depth_categories,
            breadth_categories=request.breadth_categories,
            depth_ratio=request.depth_ratio,
            max_credits=request.max_credits
        )
        
    except Exception as e:
        logger.error(f"Simple recommendation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Simple recommendation failed: {str(e)}")

@app.post("/recommendations/hybrid", response_model=HybridRecommendationResponse)
async def get_hybrid_recommendations(request: HybridRecommendationRequest, db: Session = Depends(get_db)):
    """
    Get course recommendations using the hybrid LLM + semantic similarity recommender.
    
    This endpoint combines:
    - T-shape approach for structured category-based recommendations
    - LLM-based course categorization and weighting
    - Semantic similarity for custom interests and categories
    - Vector embeddings for content-based matching
    
    Features:
    - Custom categories with semantic matching (e.g., "Programming_C": "programming in C language")
    - Enhanced categories for existing T-shape categories (e.g., "Business": "entrepreneurship, startups, management")
    - Semantic interests for flexible querying (e.g., "I want to learn probabilistic ML")
    - Hybrid scoring with configurable weights
    - Fast mode for quick results
    - Caching for improved performance
    """
    try:
        logger.info(f"Starting hybrid recommendation for {len(request.depth_categories)} depth and {len(request.breadth_categories)} breadth categories")
        
        # Set default current credits if not provided
        current_credits = request.current_credits or {}
        
        # Convert completed courses to set
        completed_courses = set(request.completed_courses) if request.completed_courses else set()
        
        # Convert depth and breadth categories to targets
        depth_targets = {cat: 1.0 for cat in request.depth_categories}
        breadth_targets = {cat: 1.0 for cat in request.breadth_categories}
        
        # Get hybrid recommendations
        result = tshape_knapsack_hybrid(
            current_credits=current_credits,
            depth_targets=depth_targets,
            breadth_targets=breadth_targets,
            semantic_interests=request.semantic_interests,
            custom_categories=request.custom_categories,
            enhanced_categories=request.enhanced_categories,
            max_credits=request.max_credits,
            study_type=request.study_type,
            fields_of_study=request.fields_of_study,
            completed_courses=completed_courses,
            faculty=request.faculty,
            fast_mode=request.fast_mode,
            use_cache=request.use_cache,
            hybrid_alpha=request.hybrid_alpha,
            hybrid_beta=request.hybrid_beta
        )
        
        # Convert courses to response format
        recommended_courses = []
        for course in result["chosen_courses"]:
            recommended_courses.append(CourseResponse(
                id=course.id,
                course_code=course.course_code,
                course_name=course.course_name,
                course_name_en=course.course_name_en,
                course_name_en_short=course.course_name_en_short,
                credits=course.credits,
                semester=course.semester,
                faculty=course.faculty,
                study_form=course.study_form,
                study_type=course.study_type,
                completion=course.completion,
                teachers=course.teachers,
                guarantor=course.guarantor,
                outline=course.outline,
                outline_en=course.outline_en,
                goals=course.goals,
                goals_en=course.goals_en,
                learning_outcomes=course.learning_outcomes,
                learning_outcomes_en=course.learning_outcomes_en,
                prerequisites=course.prerequisites,
                prerequisites_text=course.prerequisites_text,
                prerequisites_text_en=course.prerequisites_text_en,
                fields_of_study=course.fields_of_study,
                notes=course.notes,
                is_offered=course.is_offered,
                category=course.category
            ))
        
        # Convert semantic scores to response format
        semantic_scores = {}
        for course_id, scores in result["semantic_scores"].items():
            semantic_scores[course_id] = SemanticScore(
                tshape_score=scores["tshape_score"],
                custom_score=scores["custom_score"],
                enhanced_score=scores["enhanced_score"],
                semantic_score=scores["semantic_score"],
                hybrid_score=scores["hybrid_score"]
            )
        
        logger.info(f"Hybrid recommendation completed: {len(recommended_courses)} courses recommended")
        
        return HybridRecommendationResponse(
            recommended_courses=recommended_courses,
            score_map=result["score_map"],
            semantic_scores=semantic_scores,
            filtered_count=result["filtered_count"],
            total_candidates=result["total_candidates"],
            depth_categories=request.depth_categories,
            breadth_categories=request.breadth_categories,
            semantic_interests=request.semantic_interests,
            custom_categories=request.custom_categories,
            enhanced_categories=request.enhanced_categories,
            hybrid_alpha=request.hybrid_alpha,
            hybrid_beta=request.hybrid_beta
        )
        
    except Exception as e:
        logger.error(f"Hybrid recommendation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Hybrid recommendation failed: {str(e)}")

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Subjects Recommender API",
        "version": "1.0.0",
        "endpoints": {
            "courses": "/courses",
            "search": "/search",
            "advanced_search": "/courses/advanced-search",
            "faculties": "/faculties",
            "semesters": "/semesters",
            "teachers": "/teachers",
            "guarantors": "/guarantors",
            "categories": "/categories",
            "course_by_code": "/courses/{course_code}",
            "tshape_analyze": "/tshape/analyze",
            "simple_recommendations": "/recommendations/simple",
            "hybrid_recommendations": "/recommendations/hybrid (supports enhanced categories)",
            "scheduler_status": "/scheduler/status",
            "trigger_update": "/scheduler/trigger-update",
            "trigger_cleanup": "/scheduler/trigger-cleanup"
        }
    }

@app.get("/courses", response_model=List[CourseResponse])
async def get_courses(
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum number of records to return"),
    faculty: Optional[str] = Query(None, description="Filter by faculty"),
    semester: Optional[str] = Query(None, description="Filter by semester"),
    db: Session = Depends(get_db)
):
    """Get all courses with optional filtering and pagination"""
    query = db.query(Course)
    
    if faculty:
        query = query.filter(Course.faculty.ilike(f"%{faculty}%"))
    
    if semester:
        query = query.filter(Course.semester.ilike(f"%{semester}%"))
    
    courses = query.offset(skip).limit(limit).all()
    return courses

@app.get("/courses/advanced-search")
async def advanced_search_courses(
    q: Optional[str] = Query(None, description="Search query for course name or description"),
    faculty: Optional[str] = Query(None, description="Filter by faculty"),
    semester: Optional[str] = Query(None, description="Filter by semester"),
    min_credits: Optional[int] = Query(None, ge=0, description="Minimum credits"),
    max_credits: Optional[int] = Query(None, ge=0, description="Maximum credits"),
    teacher: Optional[str] = Query(None, description="Filter by teacher"),
    guarantor: Optional[str] = Query(None, description="Filter by guarantor"),
    study_form: Optional[str] = Query(None, description="Filter by study form"),
    study_type: Optional[str] = Query(None, description="Filter by study type"),
    completion: Optional[str] = Query(None, description="Filter by completion type"),
    category: Optional[str] = Query(None, description="Filter by category"),
    limit: int = Query(50, ge=1, le=200, description="Maximum number of results"),
    db: Session = Depends(get_db)
):
    """Advanced search with multiple filters"""
    query = db.query(Course)
    
    if q:
        query = query.filter(
            (Course.course_name.ilike(f"%{q}%")) |
            (Course.course_name_en.ilike(f"%{q}%")) |
            (Course.goals.ilike(f"%{q}%")) |
            (Course.learning_outcomes.ilike(f"%{q}%"))
        )
    
    if faculty:
        query = query.filter(Course.faculty.ilike(f"%{faculty}%"))
    
    if semester:
        query = query.filter(Course.semester.ilike(f"%{semester}%"))
    
    if min_credits is not None:
        query = query.filter(Course.credits >= min_credits)
    
    if max_credits is not None:
        query = query.filter(Course.credits <= max_credits)
    
    if teacher:
        query = query.filter(Course.teachers.ilike(f"%{teacher}%"))
    
    if guarantor:
        query = query.filter(Course.guarantor.ilike(f"%{guarantor}%"))
    
    if study_form:
        query = query.filter(Course.study_form.ilike(f"%{study_form}%"))
    
    if study_type:
        query = query.filter(Course.study_type.ilike(f"%{study_type}%"))
    
    if completion:
        query = query.filter(Course.completion.ilike(f"%{completion}%"))
    
    if category:
        query = query.filter(Course.category.ilike(f"%{category}%"))
    
    courses = query.limit(limit).all()
    return courses

@app.get("/courses/{course_code}", response_model=CourseResponse)
async def get_course_by_code(course_code: str, db: Session = Depends(get_db)):
    """Get a specific course by its code"""
    course = db.query(Course).filter(Course.course_code == course_code).first()
    if not course:
        raise HTTPException(status_code=404, detail=f"Course with code {course_code} not found")
    return course

@app.get("/search", response_model=List[CourseResponse])
async def search_courses(
    q: str = Query(..., description="Search query for course name or description"),
    faculty: Optional[str] = Query(None, description="Filter by faculty"),
    semester: Optional[str] = Query(None, description="Filter by semester"),
    min_credits: Optional[int] = Query(None, ge=0, description="Minimum credits"),
    max_credits: Optional[int] = Query(None, ge=0, description="Maximum credits"),
    category: Optional[str] = Query(None, description="Filter by category"),
    limit: int = Query(50, ge=1, le=200, description="Maximum number of results"),
    db: Session = Depends(get_db)
):
    """Search courses by text query with optional filters"""
    query = db.query(Course).filter(
        (Course.course_name.ilike(f"%{q}%")) |
        (Course.course_name_en.ilike(f"%{q}%")) |
        (Course.course_name_en_short.ilike(f"%{q}%")) |
        (Course.goals.ilike(f"%{q}%")) |
        (Course.goals_en.ilike(f"%{q}%")) |
        (Course.learning_outcomes.ilike(f"%{q}%")) |
        (Course.learning_outcomes_en.ilike(f"%{q}%")) |
        (Course.prerequisites_text.ilike(f"%{q}%")) |
        (Course.prerequisites_text_en.ilike(f"%{q}%")) |
        (Course.outline.ilike(f"%{q}%")) |
        (Course.outline_en.ilike(f"%{q}%")) |
        (Course.teachers.ilike(f"%{q}%")) |
        (Course.guarantor.ilike(f"%{q}%")) |
        (Course.notes.ilike(f"%{q}%"))
    )
    
    if faculty:
        query = query.filter(Course.faculty.ilike(f"%{faculty}%"))
    
    if semester:
        query = query.filter(Course.semester.ilike(f"%{semester}%"))
    
    if min_credits is not None:
        query = query.filter(Course.credits >= min_credits)
    
    if max_credits is not None:
        query = query.filter(Course.credits <= max_credits)
    
    if category:
        query = query.filter(Course.category.ilike(f"%{category}%"))
    
    courses = query.limit(limit).all()
    return courses

@app.get("/faculties")
async def get_faculties(db: Session = Depends(get_db)):
    """Get list of all faculties"""
    faculties = db.query(Course.faculty).distinct().filter(Course.faculty.isnot(None)).all()
    return [faculty[0] for faculty in faculties if faculty[0]]

@app.get("/semesters")
async def get_semesters(db: Session = Depends(get_db)):
    """Get list of all semesters"""
    semesters = db.query(Course.semester).distinct().filter(Course.semester.isnot(None)).all()
    return [semester[0] for semester in semesters if semester[0]]

@app.get("/stats")
async def get_stats(db: Session = Depends(get_db)):
    """Get basic statistics about the courses"""
    total_courses = db.query(Course).count()
    total_faculties = db.query(Course.faculty).distinct().filter(Course.faculty.isnot(None)).count()
    total_semesters = db.query(Course.semester).distinct().filter(Course.semester.isnot(None)).count()
    
    # Average credits
    avg_credits = db.query(Course.credits).filter(Course.credits.isnot(None)).all()
    avg_credits = sum(credits[0] for credits in avg_credits if credits[0]) / len(avg_credits) if avg_credits else 0
    
    # New statistics from enhanced data
    total_teachers = db.query(Course.teachers).distinct().filter(Course.teachers.isnot(None)).count()
    total_guarantors = db.query(Course.guarantor).distinct().filter(Course.guarantor.isnot(None)).count()
    
    # Enrollment statistics
    total_enrolled = db.query(Course.enrolled_count).filter(Course.enrolled_count.isnot(None)).all()
    total_enrolled = sum(count[0] for count in total_enrolled if count[0]) if total_enrolled else 0
    
    total_successful = db.query(Course.successful_count).filter(Course.successful_count.isnot(None)).all()
    total_successful = sum(count[0] for count in total_successful if count[0]) if total_successful else 0
    
    return {
        "total_courses": total_courses,
        "total_faculties": total_faculties,
        "total_semesters": total_semesters,
        "average_credits": round(avg_credits, 2),
        "total_teachers": total_teachers,
        "total_guarantors": total_guarantors,
        "total_enrolled": total_enrolled,
        "total_successful": total_successful
    }

@app.get("/teachers")
async def get_teachers(db: Session = Depends(get_db)):
    """Get list of all teachers"""
    teachers = db.query(Course.teachers).distinct().filter(Course.teachers.isnot(None)).all()
    return [teacher[0] for teacher in teachers if teacher[0]]

@app.get("/guarantors")
async def get_guarantors(db: Session = Depends(get_db)):
    """Get list of all course guarantors"""
    guarantors = db.query(Course.guarantor).distinct().filter(Course.guarantor.isnot(None)).all()
    return [guarantor[0] for guarantor in guarantors if guarantor[0]]


@app.get("/categories")
async def get_categories(
        faculty: Optional[str] = Query(None, description="Filter by faculty"),
        db: Session = Depends(get_db)
):
    """Get list of all course categories (optionally filtered by faculty)"""
    query = db.query(Course.category).distinct().filter(Course.category.isnot(None))

    if faculty:
        query = query.filter(Course.faculty == faculty)

    categories = query.all()
    return [category[0] for category in categories if category[0]]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
