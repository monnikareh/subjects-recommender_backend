from sqlalchemy import (
    Column, Integer, String, Text, Boolean, Float, UniqueConstraint, DateTime
)
from sqlalchemy.orm import declarative_base
from datetime import datetime

Base = declarative_base()

class Course(Base):
    """
    SQLAlchemy model representing a course in the database.
    
    This model contains comprehensive course information including:
    - Basic course information (code, name, credits, etc.)
    - Course management details (guarantor, teachers, etc.)
    - Prerequisites and requirements
    - Study information (form, type, fields)
    - Course content (goals, outline, learning outcomes)
    - Evaluation and teaching methods
    - Registration and enrollment statistics
    - Grade distribution
    - Category assignment for T-shape analysis
    """
    __tablename__ = "courses"

    id = Column(Integer, primary_key=True)
    
    # Basic course information
    course_code = Column(String(20), nullable=False)  # F_PREDM_KOD
    course_code_without_faculty = Column(String(20))  # F_PREDM_KOD_BEZ_FAK
    faculty = Column(Text)  # F_PREDM_FAKULTA - Changed to Text since it can be long
    course_name = Column(String(255), nullable=False)  # F_PREDM_NAZEV
    course_name_en = Column(String(255))  # F_PREDM_NAZEV_ANGL
    course_name_en_short = Column(String(255))  # F_PREDM_NAZEV_ANGL_KR
    teaching_language = Column(Text)  # F_PREDM_VYUC_JAZYK - Changed to Text since it can be long
    semester = Column(Text)  # F_PREDM_OBDOBI - Changed to Text since it can be long
    credits = Column(Integer)  # F_PREDM_KREDITY
    credits_count = Column(Integer)  # F_PREDM_KREDITY_POCET
    credits_study = Column(Text)  # F_PREDM_KREDITY_STUD - Changed to Text since it can be long
    completion = Column(Text)  # F_PREDM_UKONCENI - Changed to Text since it can be long
    
    # Course management
    guarantor = Column(Text)  # F_PREDM_GARANT - Changed to Text since it can be long
    guarantor_department = Column(Text)  # F_PREDM_GARANTNI_ODDELENI - Changed to Text since it can be long
    faculty_inclusion = Column(Text)  # F_PREDM_ZARAZENI_NA_FAK - Changed to Text since it can be long
    supplier_workplace = Column(Text)  # F_PREDM_DODAVATELSKE_PRACOVISTE - Changed to Text since it can be long
    contact_person = Column(Text)  # F_PREDM_KONTAKTNI_OSOBA - Changed to Text since it can be long
    teachers = Column(Text)  # F_PREDM_UCITELE
    teacher_info = Column(Text)  # F_PREDM_INFOUCITELE
    semester_count = Column(Text)  # F_PREDM_SEMSKPOCET - Changed to Text since it can be long
    
    # Prerequisites and requirements
    prerequisites = Column(Text)  # F_PREDM_PREDPOKLADY
    prerequisites_text = Column(Text)  # F_PREDM_TEXTPREDPOKLADY
    prerequisites_text_en = Column(Text)  # F_PREDM_TEXTPREDPOKLADY_ANGL
    max_limit = Column(Text)  # F_PREDM_LIMITMAX - Changed to Text since it can be long
    max_limit_notes = Column(Text)  # F_PREDM_LIMITMAX_POZN
    
    # Study information
    fields_of_study = Column(Text)  # F_PREDM_OBORY
    study_form = Column(String(200))  # F_PREDM_FORMA_STUDIA
    study_type = Column(String(200))  # F_PREDM_TYP_STUDIA
    
    # Course scope and schedule
    scope_1 = Column(Text)  # F_PREDM_ROZSAH - Changed to Text since it can be long
    scope = Column(Text)  # F_PREDM_ROZSAHY - Changed to Text since it can be long
    schedule = Column(Text)  # F_PREDM_VYUKAPROBIHA - Changed to Text since it can be long
    schedule_notes = Column(Text)  # F_PREDM_VYUKAPROBIHA_POZN
    is_listed = Column(Text)  # F_PREDM_VYPISUJESE - Changed to Text since it can be long
    is_offered = Column(String(50))  # F_PREDM_VYPSAN
    schedule_details = Column(Text)  # F_PREDM_ROZVRH
    availability = Column(Text)  # F_PREDM_DOSTUPNOST - Changed to Text since it can be long
    
    # Course attributes and goals
    attributes = Column(Text)  # F_PREDM_ATRIBUTY
    attribute_abbreviation = Column(Text)  # F_PREDM_HODNATR - Changed to Text since it can be long
    goals = Column(Text)  # F_PREDM_CILEPREDMETU
    goals_en = Column(Text)  # F_PREDM_CILEPREDMETU_ANGL
    outline = Column(Text)  # F_PREDM_OSNOVA
    outline_en = Column(Text)  # F_PREDM_OSNOVA_ANGL
    
    # Evaluation and teaching methods
    evaluation_methods = Column(Text)  # F_PREDM_METODYHODNOCENI
    evaluation_methods_en = Column(Text)  # F_PREDM_METODYHODNOCENI_ANGL
    teaching_methods = Column(Text)  # F_PREDM_VYUKOVEMETODY
    teaching_methods_en = Column(Text)  # F_PREDM_VYUKOVEMETODY_ANGL
    learning_outcomes = Column(Text)  # F_PREDM_VYSTUPYZUCENI
    learning_outcomes_en = Column(Text)  # F_PREDM_VYSTUPYZUCENI_ANGL
    
    # Additional information
    syllabus = Column(Text)  # F_PREDM_SYLLIT - Changed to Text since it can contain long content
    offer_outside_fields = Column(String(50))  # F_PREDM_NABIZETMIMOOBORY
    notes = Column(Text)  # F_PREDM_POZN
    follow_up = Column(Text)  # F_PREDM_NAVAZUJICI
    
    # Registration and enrollment statistics
    registered_count = Column(Integer)  # F_PREDM_POCET_ZAREG
    registered_only_count = Column(Integer)  # F_PREDM_POCET_POUZE_ZAREG
    enrolled_count = Column(Integer)  # F_PREDM_POCET_ZAPS
    enrolled_form_count = Column(Integer)  # F_PREDM_POCET_ZAPS_FORMA
    enrolled_only_count = Column(Integer)  # F_PREDM_POCET_POUZE_ZAPS
    successful_count = Column(Integer)  # F_PREDM_POCET_USP
    recognized_count = Column(Integer)  # F_PREDM_POCET_UZN
    average_grade = Column(Float)  # F_PREDM_PRUMER
    
    # Grade distribution
    grade_a_count = Column(Integer)  # F_PREDM_POCET_HODN_A
    grade_b_count = Column(Integer)  # F_PREDM_POCET_HODN_B
    grade_c_count = Column(Integer)  # F_PREDM_POCET_HODN_C
    grade_d_count = Column(Integer)  # F_PREDM_POCET_HODN_D
    grade_e_count = Column(Integer)  # F_PREDM_POCET_HODN_E
    grade_f_count = Column(Integer)  # F_PREDM_POCET_HODN_F
    grade_p_count = Column(Integer)  # F_PREDM_POCET_HODN_P
    grade_n_count = Column(Integer)  # F_PREDM_POCET_HODN_N
    grade_m_count = Column(Integer)  # F_PREDM_POCET_HODN_M
    grade_z_count = Column(Integer)  # F_PREDM_POCET_HODN_Z
    
    # Additional statistics
    exam_count = Column(Integer)  # F_PREDM_POCET_ZKOUS
    semester_group_enrolled = Column(Integer)  # F_PREDM_POCET_ZAPS_SEMSKUP
    math_faculty_registered = Column(Integer)  # F_PREDM_POCET_ZAREG_MATFAK
    math_faculty_enrolled = Column(Integer)  # F_PREDM_POCET_ZAPS_MATFAK
    math_faculty_successful = Column(Integer)  # F_PREDM_POCET_USP_MATFAK
    foreign_faculty_registered = Column(Integer)  # F_PREDM_POCET_ZAREG_CIZIFAK
    foreign_faculty_enrolled = Column(Integer)  # F_PREDM_POCET_ZAPS_CIZIFAK
    foreign_faculty_successful = Column(Integer)  # F_PREDM_POCET_USP_CIZIFAK
    faculty_registered = Column(Integer)  # F_PREDM_POCET_ZAREG_FAK
    faculty_enrolled = Column(Integer)  # F_PREDM_POCET_ZAPS_FAK
    faculty_successful = Column(Integer)  # F_PREDM_POCET_USP_FAK
    mo_successful = Column(Integer)  # F_PREDM_POCET_USP_MO
    co_successful = Column(Integer)  # F_PREDM_POCET_USP_CO
    category = Column(String(255))  # e.g., '14_security_authentication_cryptographic_cryptography'

    # Additional metadata
    survey_cancelled = Column(String(50))  # F_PREDM_ANKETA_VYRAZEN
    gender_publication = Column(String(50))  # F_PREDM_ZVEREJNENI_POHLAVI
    
    # Keywords extracted from course content
    keywords = Column(Text)  # Extracted keywords using spaCy
    
    # Define unique constraint for course_code + faculty + semester combination
    __table_args__ = (
        UniqueConstraint('course_code', 'faculty', 'semester', name='uq_course_faculty_semester'),
    )


class Feedback(Base):
    """
    SQLAlchemy model representing user feedback.
    
    Stores feedback text submitted by users along with timestamps
    for creation and last update.
    """
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, index=True)
    text = Column(Text, nullable=False)  # The feedback text content
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)  # When the feedback was created
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)  # When the feedback was last updated
