from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel

from app.db.database import SessionLocal
from app.db.models import Course

# Pydantic models for API responses
class CourseResponse(BaseModel):
    id: int
    course_code: str
    faculty: Optional[str]
    course_name: str
    course_name_en: Optional[str]
    semester: Optional[str]
    credits: Optional[int]
    completion: Optional[str]
    
    # Prerequisites and requirements
    prerequisites: Optional[str]
    prerequisites_text: Optional[str]
    
    # Study information
    fields_of_study: Optional[str]
    study_form: Optional[str]
    study_type: Optional[str]
    
    # Course scope and schedule
    scope_1: Optional[str]
    scope: Optional[str]
    schedule: Optional[str]
    schedule_notes: Optional[str]
    
    # Course attributes and goals
    attributes: Optional[str]
    goals: Optional[str]
    
    # Evaluation and teaching methods
    evaluation_methods: Optional[str]
    teaching_methods: Optional[str]
    learning_outcomes: Optional[str]
    
    # Additional information
    offer_outside_fields: Optional[str]
    follow_up: Optional[str]

    class Config:
        from_attributes = True

class CourseSearch(BaseModel):
    query: str
    faculty: Optional[str] = None
    semester: Optional[str] = None
    min_credits: Optional[int] = None
    max_credits: Optional[int] = None

# FastAPI app instance
app = FastAPI(
    title="Subjects Recommender API",
    description="API for managing and searching university courses",
    version="1.0.0"
)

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

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Subjects Recommender API",
        "version": "1.0.0",
        "endpoints": {
            "courses": "/courses",
            "search": "/search",
            "faculties": "/faculties",
            "semesters": "/semesters",
            "course_by_code": "/courses/{course_code}"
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
    limit: int = Query(50, ge=1, le=200, description="Maximum number of results"),
    db: Session = Depends(get_db)
):
    """Search courses by text query with optional filters"""
    query = db.query(Course).filter(
        (Course.course_name.ilike(f"%{q}%")) |
        (Course.course_name_en.ilike(f"%{q}%")) |
        (Course.goals.ilike(f"%{q}%")) |
        (Course.learning_outcomes.ilike(f"%{q}%")) |
        (Course.prerequisites_text.ilike(f"%{q}%"))
    )
    
    if faculty:
        query = query.filter(Course.faculty.ilike(f"%{faculty}%"))
    
    if semester:
        query = query.filter(Course.semester.ilike(f"%{semester}%"))
    
    if min_credits is not None:
        query = query.filter(Course.credits >= min_credits)
    
    if max_credits is not None:
        query = query.filter(Course.credits <= max_credits)
    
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
    
    return {
        "total_courses": total_courses,
        "total_faculties": total_faculties,
        "total_semesters": total_semesters,
        "average_credits": round(avg_credits, 2)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
