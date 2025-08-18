from sqlalchemy import (
    Column, Integer, String, Text
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class Course(Base):
    __tablename__ = "courses"

    id = Column(Integer, primary_key=True)
    
    # Basic course information
    course_code = Column(String(20), unique=True, nullable=False)
    faculty = Column(String(50))
    course_name = Column(String(255), nullable=False)
    course_name_en = Column(String(255))
    semester = Column(String(50))  # "Období typ"
    credits = Column(Integer)
    completion = Column(String(50))  # "Ukončení"
    
    # Prerequisites and requirements
    prerequisites = Column(Text)  # "Předpoklady"
    prerequisites_text = Column(Text)  # "Text předpoklady"
    
    # Study information
    fields_of_study = Column(Text)  # "Obory"
    study_form = Column(String(50))  # "Forma studia"
    study_type = Column(String(50))  # "Typ studia"
    
    # Course scope and schedule
    scope_1 = Column(String(50))  # "Rozsah 1"
    scope = Column(String(50))  # "Rozsahy"
    schedule = Column(String(50))  # "Výuka probíhá"
    schedule_notes = Column(Text)  # "Pozn. k výuce"
    
    # Course attributes and goals
    attributes = Column(Text)  # "Atributy"
    goals = Column(Text)  # "Cíle předmětu"
    
    # Evaluation and teaching methods
    evaluation_methods = Column(Text)  # "Metody hodnocení"
    teaching_methods = Column(Text)  # "Výukové metody"
    learning_outcomes = Column(Text)  # "Výstupy z učení"
    
    # Additional information
    offer_outside_fields = Column(String(10))  # "Nabízet mimo obory"
    follow_up = Column(Text)  # "Navazující"
