import atexit
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.api_models import TShapeResponse, TShapeRequest, CategoryInfo, RecommendationResponse, RecommendationRequest, \
    CourseResponse, RoleTemplates, RoleCategory, FeedbackResponse, FeedbackCreate, TaskStatusResponse, \
    TaskCreateResponse
from app.courses_update.update_subjects import update_subjects
from app.db.database import SessionLocal, get_courses_from_database
from app.db.models import Course, Feedback
from app.logger_definition import logger
from app.task_manager import task_manager

sys.path.append(os.path.join(os.path.dirname(__file__), 't-shape_generator'))

from app.recommender.recommender import (
    compute_targets,
    generate_recommendations, get_available_categories, process_sentence_categories, remove_duplicit_cats
)
from app.recommender.embedder import initialize_cache_with_all_courses
from app.tshape_generator import tshape_generator

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    if not scheduler.running:
        logger.info("Scheduler started successfully")

    yield

    if scheduler.running:
        scheduler.shutdown()
        logger.info("Scheduler shut down successfully")

app = FastAPI(
    title="Subjects Recommender API",
    description="API for managing and searching university courses",
    version="1.0.0",
    lifespan=lifespan
)

scheduler = BackgroundScheduler()


def cleanup_outputs_job():
    """Scheduled job to clean old files from outputs folder"""
    try:
        logger.info("Starting scheduled cleanup job for outputs folder")
        
        outputs_path = Path("app/subjects_update/subject_generator/prezentator_outputs")
        
        if not outputs_path.exists():
            logger.warning("Outputs folder does not exist, skipping cleanup")
            return
        
        cutoff_time = time.time() - (30 * 24 * 60 * 60)  # 30 days in seconds
        
        total_files_removed = 0
        total_size_freed = 0
        
        for root, dirs, files in os.walk(outputs_path):
            for file in files:
                file_path = Path(root) / file
                try:
                    file_mtime = file_path.stat().st_mtime
                    
                    # If file is older than cutoff time, remove it
                    if file_mtime < cutoff_time:
                        file_size = file_path.stat().st_size
                        file_path.unlink()
                        total_files_removed += 1
                        total_size_freed += file_size
                        logger.debug(f"Removed old file: {file_path}")
                        
                except (OSError, PermissionError) as e:
                    logger.warning(f"Could not remove file {file_path}: {e}")
        
        logger.info(f"Cleanup completed: removed {total_files_removed} files, freed {total_size_freed / (1024*1024):.2f} MB")
        
    except Exception as e:
        logger.error(f"Scheduled cleanup job failed: {e}")

def refresh_embeddings_cache_job():
    """Scheduled job to refresh embeddings cache"""
    try:
        logger.info("Starting scheduled embeddings cache refresh job")
        
        courses = get_courses_from_database(faculty='FI')
        if not courses:
            logger.warning("No courses found for cache refresh")
            return
        
        initialize_cache_with_all_courses(courses, force_rebuild=True)
        
        logger.info(f"Embeddings cache refresh completed for {len(courses)} courses")
        
    except Exception as e:
        logger.error(f"Scheduled embeddings cache refresh job failed: {e}")


# Schedule the cleanup job to run weekly on Sunday at 2 AM
scheduler.add_job(
    func=cleanup_outputs_job,
    trigger=CronTrigger(day_of_week="sun", hour=2, minute=0),
    id="cleanup_outputs_weekly",
    name="Clean old files from outputs folder weekly on Sunday at 2 AM",
    replace_existing=True
)

# Schedule the embeddings cache refresh job to run daily at 3 AM
scheduler.add_job(
    func=refresh_embeddings_cache_job,
    trigger=CronTrigger(hour=3, minute=0),
    id="refresh_embeddings_cache_daily",
    name="Refresh embeddings cache daily at 3 AM",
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

def get_db():
    """
    FastAPI dependency to get a database session.
    
    Yields:
        Session: SQLAlchemy database session
        
    Note:
        The session is automatically closed after the request is processed.
    """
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
            "next_run_time": str(job.next_run_time) if hasattr(job, 'next_run_time') and job.next_run_time else "Not scheduled",
            "trigger": str(job.trigger)
        })
    
    return {
        "scheduler_running": scheduler.running,
        "total_jobs": len(jobs),
        "jobs": jobs
    }


@app.post("/scheduler/trigger-cleanup")
async def trigger_cleanup_manually():
    """Manually trigger the cleanup job for outputs folder"""
    try:
        cleanup_outputs_job()
        return {"message": "Cleanup job triggered successfully", "status": "running"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to trigger cleanup job: {str(e)}")

@app.post("/scheduler/trigger-cache-refresh")
async def trigger_cache_refresh_manually():
    """Manually trigger the embeddings cache refresh job"""
    try:
        refresh_embeddings_cache_job()
        return {"message": "Cache refresh job triggered successfully", "status": "running"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to trigger cache refresh job: {str(e)}")

@app.post("/tshape/analyze", response_model=TShapeResponse)
async def analyze_tshape(request: TShapeRequest, db: Session = Depends(get_db)):
    """
    Analyze T-shape profile from a list of subjects.
    
    This endpoint takes a list of subjects with their credits and analyzes
    the T-shape profile by categorizing subjects using the database categories.
    """
    try:

        logger.info("Loading courses from database for T-shape analysis")
        
        if request.faculty_filter:
            database_courses = get_courses_from_database(request.faculty_filter)
        else:
            database_courses = get_courses_from_database()
        if not database_courses:
                raise HTTPException(status_code=500, detail="No courses found in database")

        additional_subjects = []

        # If completed_courses list is provided, fetch course information and add to subjects
        if request.completed_courses:
            logger.info(f"Processing {len(request.completed_courses)} completed courses")
            additional_subjects = tshape_generator.get_courses_as_subject_data(
                request.completed_courses, 
                database_courses
            )

        subjects_data = []
        for subject in request.subjects:
            subjects_data.append({
                'Subject': subject.name,
                'Description': subject.description or '',
                'Credits': subject.credits
            })

        for subject in additional_subjects:
            subjects_data.append({
                'Subject': subject.name,
                'Description': subject.description or '',
                'Credits': subject.credits
            })

        subjects_df = pd.DataFrame(subjects_data)
        
        if subjects_df.empty:
            raise HTTPException(status_code=400, detail="No subjects provided for analysis")
        
        logger.info(f"Starting database-based categorization for {len(subjects_df)} subjects")
        subjects_df = tshape_generator.categorize_subjects_from_database(subjects_df, database_courses)
        
        depth, breadth, depth_categories, breadth_categories, category_percentages, threshold_used = tshape_generator.compute_tshape(
            subjects_df, 
            min_percentage=request.min_percentage
        )
        
        if hasattr(category_percentages, 'to_dict'):
            category_percentages_dict = category_percentages.to_dict()
        else:
            category_percentages_dict = dict(category_percentages)
        
        category_credits = subjects_df.groupby('Category')['Credits'].sum()
        total_credits = subjects_df['Credits'].sum()
        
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
        
        all_categories.sort(key=lambda x: x.percentage, reverse=True)
        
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


def get_recommendations_task(request: RecommendationRequest, task_id: str):
    """
    Background task function to generate course recommendations.
    
    This function processes a recommendation request asynchronously:
    - Maps sentence-based categories to actual category names if provided
    - Computes target credits for depth and breadth categories
    - Generates course recommendations using linear optimization
    - Updates the task status throughout the process
    
    Args:
        request: RecommendationRequest containing user preferences and constraints
        task_id: Unique identifier for tracking this task's progress
        
    Note:
        This function is designed to run in a background thread and updates
        the task manager with progress and results.
    """
    try:
        task_manager.start_task(task_id)
        
        logger.info(
            f"[Task {task_id}] Starting recommendation generation for {len(request.depth_categories or [])} depth and {len(request.breadth_categories or [])} breadth categories")

        current_credits = request.current_credits or {}
        
        if request.category_target_texts is None:
            request.category_target_texts = {}
            
        if request.depth_categories is None:
            request.depth_categories = []
        if request.breadth_categories is None:
            request.breadth_categories = []

        available_categories = get_available_categories(faculty=request.faculty)
        if request.depth_sentences:

            if isinstance(request.depth_sentences, dict):
                depth_sentences = {int(k): v for k, v in request.depth_sentences.items()}
            else:
                depth_sentences = request.depth_sentences

            depth_result = process_sentence_categories(depth_sentences, available_categories, request.faculty)

            for index, category_name in depth_result['index_mapping'].items():
                request.depth_categories.insert(index, category_name)

            request.category_target_texts.update(depth_result['semantic_filters'])

        if request.breadth_sentences:
            if isinstance(request.breadth_sentences, dict):
                breadth_sentences = {int(k): v for k, v in request.breadth_sentences.items()}
            else:
                breadth_sentences = request.breadth_sentences

            breadth_result = process_sentence_categories(breadth_sentences, available_categories, request.faculty)

            for index, category_name in breadth_result['index_mapping'].items():
                request.breadth_categories.insert(index, category_name)

            request.category_target_texts.update(breadth_result['semantic_filters'])

        depth, breadth = remove_duplicit_cats(request.depth_categories, request.breadth_categories)

        # Compute target credits for each category
        targets = compute_targets(
            depth_categories=depth,
            breadth_categories=breadth,
            max_credits=request.max_credits
        )

        completed_courses = set(request.completed_courses) if request.completed_courses else set()

        # Get recommendations using linear optimization
        recommended_courses = generate_recommendations(
            current_credits=current_credits,
            desired_targets=targets,
            max_credits=request.max_credits,
            study_type=request.study_type,
            fields_of_study=request.fields_of_study,
            completed_courses=completed_courses,
            target_filters=request.category_target_texts,
            semantic_mode='marginal',
            semantic_threshold=0.5,
            faculty=request.faculty
        )

        total_recommended_credits = sum(course.credits or 0 for course in recommended_courses)

        logger.info(
            f"[Task {task_id}] Generated {len(recommended_courses)} course recommendations with {total_recommended_credits} total credits")

        result = RecommendationResponse(
            recommended_courses=recommended_courses,
            targets=targets,
            total_credits=request.max_credits,
            total_recommended_credits=total_recommended_credits,
            depth_categories=depth,
            breadth_categories=breadth,
            max_credits=request.max_credits
        )
        
        task_manager.complete_task(task_id, result)
        
    except Exception as e:
        logger.error(f"[Task {task_id}] Recommendation generation failed: {e}", exc_info=True)
        task_manager.fail_task(task_id, str(e))


@app.post("/recommendations/simple", response_model=TaskCreateResponse)
async def create_recommendation_task(request: RecommendationRequest, db: Session = Depends(get_db)):
    """
    Create a background task to generate course recommendations.
    
    This endpoint immediately returns a task ID. Use the /recommendations/status/{task_id}
    endpoint to check the status and retrieve results once the task is completed.

    The recommendation uses a T-shape approach to recommend courses based on:
    - Depth categories (areas of specialization) - can be provided as category names or sentences
    - Breadth categories (areas of general knowledge) - can be provided as category names or sentences
    - Current credits in each category
    - Study type and field preferences

    You can use either:
    - Traditional approach: depth_categories and breadth_categories with exact category names
    - Sentence-based approach: depth_sentences and breadth_sentences with natural language descriptions
    - Mixed approach: combine both methods
    """
    try:
        task_id = task_manager.create_task()
        
        thread = threading.Thread(
            target=get_recommendations_task,
            args=(request, task_id),
            daemon=True
        )
        thread.start()
        
        logger.info(f"Created recommendation task {task_id}")
        
        return TaskCreateResponse(
            task_id=task_id,
            status="pending",
            message="Recommendation task created successfully."
        )
        
    except Exception as e:
        logger.error(f"Failed to create recommendation task: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to create recommendation task: {str(e)}")


@app.get("/recommendations/status/{task_id}", response_model=TaskStatusResponse)
async def get_recommendation_status(task_id: str):
    """
    Get the status and result of a recommendation task.
    
    Returns:
    - status: "pending", "running", "completed", or "failed"
    - result: The RecommendationResponse when status is "completed"
    - error: Error message when status is "failed"
    """
    task = task_manager.get_task(task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    task_dict = task.to_dict()
    
    return TaskStatusResponse(
        task_id=task_dict["task_id"],
        status=task_dict["status"],
        created_at=task_dict["created_at"],
        started_at=task_dict["started_at"],
        completed_at=task_dict["completed_at"],
        error=task_dict["error"],
        result=task_dict["result"]
    )

@app.post("/cancel/{task_id}")
async def cancel_task(task_id: str):
    """
    Cancel a running or pending task.
    
    Args:
        task_id: The unique identifier of the task to cancel
        
    Returns:
        dict: Success message with task ID
        
    Raises:
        HTTPException: 404 if the task is not found
    """
    ok = task_manager.cancel_task(task_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return {"success": True, "message": f"Cancellation requested for {task_id}"}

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
            "categories": "/categories",
            "roles": "/roles",
            "course_by_code": "/courses/{course_code}",
            "tshape_analyze": "/tshape/analyze",
            "simple_recommendations": "/recommendations/simple",
            "recommendation_status": "/recommendations/status/{task_id}",
            "scheduler_status": "/scheduler/status",
            "trigger_cleanup": "/scheduler/trigger-cleanup",
            "trigger_cache_refresh": "/scheduler/trigger-cache-refresh",
            "feedback": "/feedback",
            "feedback_by_id": "/feedback/{feedback_id}",
            "task_cancellation": "/cancel/{task_id}",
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

@app.get("/roles", response_model=List[RoleTemplates])
async def get_role_templates():
    """
    Get list of all role templates with their depth and breadth categories.
    
    This endpoint reads JSON files from the tshape_templates folder and returns
    the role name (from filename) along with their depth and breadth categories.
    """
    try:
        
        templates_path = Path("app/tshape_generator/tshape_templates")
        
        if not templates_path.exists():
            raise HTTPException(status_code=404, detail="Templates folder not found")
        
        role_templates = []
        
        json_files = list(templates_path.glob("*.json"))
        
        for json_file in json_files:
            try:
                role_name = json_file.stem
                
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if "Depth" in data and "Breadth" in data:
                    depth_data = data["Depth"]
                    breadth_data = data["Breadth"]
                else:
                    role_data = None
                    for key, value in data.items():
                        if isinstance(value, dict) and "Depth" in value and "Breadth" in value:
                            role_data = value
                            break
                    
                    if role_data:
                        depth_data = role_data.get("Depth", {})
                        breadth_data = role_data.get("Breadth", {})
                    else:
                        logger.warning(f"Skipping {json_file.name}: unexpected structure")
                        continue
                
                depth_categories = []
                for category_name, description in depth_data.items():
                    depth_categories.append(RoleCategory(
                        name=category_name,
                        description=description
                    ))
                
                breadth_categories = []
                for category_name, description in breadth_data.items():
                    breadth_categories.append(RoleCategory(
                        name=category_name,
                        description=description
                    ))
                
                role_template = RoleTemplates(
                    role=role_name,
                    depth_categories=depth_categories,
                    breadth_categories=breadth_categories
                )
                
                role_templates.append(role_template)
                
            except (json.JSONDecodeError, KeyError, Exception) as e:
                logger.warning(f"Error processing {json_file.name}: {e}")
                continue
        
        if not role_templates:
            raise HTTPException(status_code=404, detail="No valid role templates found")
        
        logger.info(f"Loaded {len(role_templates)} role templates")
        return role_templates
        
    except Exception as e:
        logger.error(f"Failed to load role templates: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load role templates: {str(e)}")

@app.post("/feedback", response_model=FeedbackResponse)
async def create_feedback(feedback: FeedbackCreate, db: Session = Depends(get_db)):
    """
    Create new feedback entry.
    
    This endpoint allows users to submit feedback text which will be stored in the database.
    """
    try:
        db_feedback = Feedback(text=feedback.text)
        db.add(db_feedback)
        db.commit()
        db.refresh(db_feedback)
        
        logger.info(f"Created new feedback with ID: {db_feedback.id}")
        
        return FeedbackResponse(
            id=db_feedback.id,
            text=db_feedback.text,
            created_at=db_feedback.created_at.isoformat(),
            updated_at=db_feedback.updated_at.isoformat()
        )
        
    except Exception as e:
        logger.error(f"Failed to create feedback: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to create feedback: {str(e)}")

@app.delete("/feedback/{feedback_id}")
async def delete_feedback(feedback_id: int, db: Session = Depends(get_db)):
    """
    Delete feedback by ID.
    
    This endpoint allows deletion of feedback entries by their ID.
    """
    try:
        db_feedback = db.query(Feedback).filter(Feedback.id == feedback_id).first()
        
        if not db_feedback:
            raise HTTPException(status_code=404, detail=f"Feedback with ID {feedback_id} not found")
        
        db.delete(db_feedback)
        db.commit()
        
        logger.info(f"Deleted feedback with ID: {feedback_id}")
        
        return {"message": f"Feedback with ID {feedback_id} deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete feedback {feedback_id}: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to delete feedback: {str(e)}")

@app.get("/feedback", response_model=List[FeedbackResponse])
async def get_feedback(
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum number of records to return"),
    db: Session = Depends(get_db)
):
    """
    Get all feedback entries with optional pagination.
    
    This endpoint retrieves feedback entries from the database with pagination support.
    """
    try:
        feedback_entries = db.query(Feedback).offset(skip).limit(limit).all()
        
        return [
            FeedbackResponse(
                id=feedback.id,
                text=feedback.text,
                created_at=feedback.created_at.isoformat(),
                updated_at=feedback.updated_at.isoformat()
            )
            for feedback in feedback_entries
        ]
        
    except Exception as e:
        logger.error(f"Failed to retrieve feedback: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve feedback: {str(e)}")

@app.get("/feedback/{feedback_id}", response_model=FeedbackResponse)
async def get_feedback_by_id(feedback_id: int, db: Session = Depends(get_db)):
    """
    Get specific feedback by ID.
    
    This endpoint retrieves a specific feedback entry by its ID.
    """
    try:
        feedback = db.query(Feedback).filter(Feedback.id == feedback_id).first()
        
        if not feedback:
            raise HTTPException(status_code=404, detail=f"Feedback with ID {feedback_id} not found")
        
        return FeedbackResponse(
            id=feedback.id,
            text=feedback.text,
            created_at=feedback.created_at.isoformat(),
            updated_at=feedback.updated_at.isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to retrieve feedback {feedback_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve feedback: {str(e)}")

def subjects_update_task(faculty: Optional[str], task_id: str):
    """
    Background task function to update subjects/courses in the database.
    
    This function runs the subject update process asynchronously:
    - Fetches and parses course data from external sources
    - Updates the database with new course information
    - Supports cancellation during execution
    
    Args:
        faculty: Optional faculty code to filter updates (None for all faculties)
        task_id: Unique identifier for tracking this task's progress
        
    Note:
        This function is designed to run in a background thread and updates
        the task manager with progress and results. It supports cancellation
        through the check_cancel callback.
    """
    try:
        task_manager.start_task(task_id)
        logger.info(f"[Task {task_id}] Starting subjects update for faculty={faculty}")

        def check_cancel() -> bool:
            """Check if the task has been cancelled."""
            t = task_manager.get_task(task_id)
            return bool(t and getattr(t, "cancelled", False))

        update_subjects(faculty=faculty, check_cancel=check_cancel)

        logger.info(f"[Task {task_id}] Subjects update finished")
        task_manager.complete_task(task_id, {"message": "Subjects update completed", "faculty": faculty})

    except Exception as e:
        if 'cancel' in str(e).lower():
            logger.info(f"[Task {task_id}] Cancelled by user")
            task_manager.fail_task(task_id, "Cancelled by user")
            return

        logger.exception(f"[Task {task_id}] Subjects update failed: {e}")
        task_manager.fail_task(task_id, str(e))

@app.post("/subjects/update", response_model=TaskCreateResponse)
async def subjects_update_endpoint(faculty: Optional[str] = Query(None, description="Faculty code to update (optional)")):
    """
    Create a background task to update subjects/courses in the database.
    
    This endpoint immediately returns a task ID. Use the /recommendations/status/{task_id}
    endpoint to check the status and retrieve results once the task is completed.
    
    Args:
        faculty: Optional faculty code to filter updates (None for all faculties)
        
    Returns:
        TaskCreateResponse: Task ID and initial status
        
    Raises:
        HTTPException: 500 if task creation fails
    """
    try:
        task_id = task_manager.create_task()

        thread = threading.Thread(target=subjects_update_task, args=(faculty, task_id), daemon=True)
        thread.start()

        logger.info(f"Started background subject update job (faculty={faculty}) as task {task_id}")
        return TaskCreateResponse(
            task_id=task_id,
            status="pending",
            message="Subject update started. Use /recommendations/status/{task_id} to check progress."
        )
    except Exception as e:
        logger.exception(f"Failed to start subject update: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to start subject update: {str(e)}")
