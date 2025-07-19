from sqlalchemy import (
    Column, Integer, String, Text, ForeignKey, create_engine
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()

class Course(Base):
    __tablename__ = "courses"

    id = Column(Integer, primary_key=True)
    course_code = Column(String(20), unique=True, nullable=False)
    course_name = Column(String(255), nullable=False)
    course_link = Column(String(500))
    completion = Column(String(50))
    semester = Column(String(50))
    credits = Column(Integer)

    prerequisites = Column(Text)
    prerequisites_comment = Column(Text)

    goals = Column(Text)
    learning_outcomes = Column(Text)
    syllabus = Column(Text)

    teachers = relationship("Teacher", back_populates="course", cascade="all, delete-orphan")

class Teacher(Base):
    __tablename__ = "teachers"

    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    course_id = Column(Integer, ForeignKey("courses.id"))
    course = relationship("Course", back_populates="teachers")