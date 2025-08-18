from sqlalchemy import (
    Column, Integer, String, Text, Boolean, Float
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class Course(Base):
    __tablename__ = "courses"

    id = Column(Integer, primary_key=True)
    
    # Basic course information
    course_code = Column(String(20), unique=True, nullable=False)  # F_PREDM_KOD
    course_code_without_faculty = Column(String(20))  # F_PREDM_KOD_BEZ_FAK
    faculty = Column(String(50))  # F_PREDM_FAKULTA
    course_name = Column(String(255), nullable=False)  # F_PREDM_NAZEV
    course_name_en = Column(String(255))  # F_PREDM_NAZEV_ANGL
    course_name_en_short = Column(String(255))  # F_PREDM_NAZEV_ANGL_KR
    teaching_language = Column(String(50))  # F_PREDM_VYUC_JAZYK
    semester = Column(String(50))  # F_PREDM_OBDOBI
    credits = Column(Integer)  # F_PREDM_KREDITY
    credits_count = Column(Integer)  # F_PREDM_KREDITY_POCET
    credits_study = Column(String(50))  # F_PREDM_KREDITY_STUD
    completion = Column(String(50))  # F_PREDM_UKONCENI
    
    # Course management
    guarantor = Column(String(100))  # F_PREDM_GARANT
    guarantor_department = Column(String(100))  # F_PREDM_GARANTNI_ODDELENI
    faculty_inclusion = Column(String(50))  # F_PREDM_ZARAZENI_NA_FAK
    supplier_workplace = Column(String(100))  # F_PREDM_DODAVATELSKE_PRACOVISTE
    contact_person = Column(String(100))  # F_PREDM_KONTAKTNI_OSOBA
    teachers = Column(Text)  # F_PREDM_UCITELE
    teacher_info = Column(Text)  # F_PREDM_INFOUCITELE
    semester_count = Column(String(50))  # F_PREDM_SEMSKPOCET
    
    # Prerequisites and requirements
    prerequisites = Column(Text)  # F_PREDM_PREDPOKLADY
    prerequisites_text = Column(Text)  # F_PREDM_TEXTPREDPOKLADY
    prerequisites_text_en = Column(Text)  # F_PREDM_TEXTPREDPOKLADY_ANGL
    max_limit = Column(String(50))  # F_PREDM_LIMITMAX
    max_limit_notes = Column(Text)  # F_PREDM_LIMITMAX_POZN
    
    # Study information
    fields_of_study = Column(Text)  # F_PREDM_OBORY
    study_form = Column(String(50))  # F_PREDM_FORMA_STUDIA
    study_type = Column(String(50))  # F_PREDM_TYP_STUDIA
    
    # Course scope and schedule
    scope_1 = Column(String(50))  # F_PREDM_ROZSAH
    scope = Column(String(50))  # F_PREDM_ROZSAHY
    schedule = Column(String(50))  # F_PREDM_VYUKAPROBIHA
    schedule_notes = Column(Text)  # F_PREDM_VYUKAPROBIHA_POZN
    is_listed = Column(String(50))  # F_PREDM_VYPISUJESE
    is_offered = Column(String(10))  # F_PREDM_VYPSAN
    schedule_details = Column(Text)  # F_PREDM_ROZVRH
    availability = Column(String(50))  # F_PREDM_DOSTUPNOST
    
    # Course attributes and goals
    attributes = Column(Text)  # F_PREDM_ATRIBUTY
    attribute_abbreviation = Column(String(50))  # F_PREDM_HODNATR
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
    syllabus = Column(String(50))  # F_PREDM_SYLLIT
    offer_outside_fields = Column(String(10))  # F_PREDM_NABIZETMIMOOBORY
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
    
    # Additional metadata
    survey_cancelled = Column(String(10))  # F_PREDM_ANKETA_VYRAZEN
    gender_publication = Column(String(10))  # F_PREDM_ZVEREJNENI_POHLAVI
