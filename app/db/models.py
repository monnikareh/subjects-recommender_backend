from sqlalchemy import (
    Column, Integer, String, Text
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class Course(Base):
    __tablename__ = "courses"

    id = Column(Integer, primary_key=True)
    course_code = Column(String(20), unique=True, nullable=False)
    faculty = Column(String(50))
    course_name = Column(String(255), nullable=False)
    course_name_en = Column(String(255))
    completion = Column(String(50))
    semester = Column(String(50))
    credits = Column(Integer)

    prerequisites = Column(Text)
    prerequisites_text = Column(Text)
    fields_of_study = Column(Text)
    offer_outside_fields = Column(String(10))  # "ANO"/"NE"
    follow_up = Column(Text)

    study_form = Column(String(50))
    study_type = Column(String(50))
    schedule = Column(String(50))
    schedule_notes = Column(Text)

    attributes = Column(Text)
    goals = Column(Text)
    evaluation_methods = Column(Text)
    teaching_methods = Column(Text)
    learning_outcomes = Column(Text)

    scope_1 = Column(String(50))
    scope = Column(String(50))
