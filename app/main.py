'''from fastapi import FastAPI

app = FastAPI()


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}

'''
from sqlalchemy import (
    Column, Integer, String, Text, ForeignKey, create_engine
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from app.scraper import scrape_courses
from app.models import Base, Course, Teacher

if __name__ == "__main__":
    # Setup database
    engine = create_engine("sqlite:///courses.db")  # persisted SQLite file
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()

    # Scrape courses
    data = scrape_courses()

    # Insert scraped data into DB
    for course_data in data:
        # Check if course_code already in DB
        existing_course = session.query(Course).filter_by(course_code=course_data.get("course_code")).first()
        if existing_course:
            print(f"Skipping duplicate course: {existing_course.course_code}")
            continue

        course = Course(
            course_code=course_data.get("course_code"),
            course_name=course_data.get("course_name"),
            course_link=course_data.get("course_link"),
            completion=course_data.get("completion"),
            semester=course_data.get("semester"),
            credits=course_data.get("credits"),
            prerequisites=course_data.get("Předpoklady"),
            prerequisites_comment=course_data.get("Předpoklady_comment"),
            goals=course_data.get("Cíle"),
            learning_outcomes=course_data.get("Výstupy z učení"),
            syllabus=course_data.get("Osnova"),
        )

        for teacher_name in course_data.get("Teachers", []):
            teacher = Teacher(name=teacher_name)
            course.teachers.append(teacher)

        session.add(course)

    session.commit()
    print(f"Added {len(data)} courses to the database.")