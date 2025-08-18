import os
import re
import json
from app.db.models import Course
from app.db.database import SessionLocal
from pathlib import Path


def latest_xml_file_export():
    base_dir = os.path.dirname(__file__)
    folder = Path(os.path.join(base_dir, '../subject_generator/prezentator_outputs'))
    files = [f for f in folder.glob('prezentator-output-*.xml') if f.is_file()]

    latest_file = max(files, key=lambda f: f.name)
    return latest_file


def parse_courses():
    xml_file = latest_xml_file_export()
    print(f"Parsing file: {xml_file.name}")
    
    # Read the file content
    with open(xml_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # The new format has JSON-like objects separated by <BR> tags
    # Each course starts with { <BR and ends with }, <BR>
    course_pattern = r'\{ <BR>(.*?)}, <BR>'
    course_matches = re.findall(course_pattern, content, re.DOTALL)
    
    if not course_matches:
        print("No course objects found")
        return []
    
    print(f"Found {len(course_matches)} course objects")
    
    # Field mapping from prezentator fields to our model fields
    field_mapping = {
        'F_PREDM_KOD': 'course_code',
        'F_PREDM_KOD_BEZ_FAK': 'course_code_without_faculty',
        'F_PREDM_FAKULTA': 'faculty',
        'F_PREDM_NAZEV': 'course_name',
        'F_PREDM_NAZEV_ANGL': 'course_name_en',
        'F_PREDM_NAZEV_ANGL_KR': 'course_name_en_short',
        'F_PREDM_VYUC_JAZYK': 'teaching_language',
        'F_PREDM_OBDOBI': 'semester',
        'F_PREDM_KREDITY': 'credits',
        'F_PREDM_KREDITY_POCET': 'credits_count',
        'F_PREDM_KREDITY_STUD': 'credits_study',
        'F_PREDM_UKONCENI': 'completion',
        'F_PREDM_GARANT': 'guarantor',
        'F_PREDM_GARANTNI_ODDELENI': 'guarantor_department',
        'F_PREDM_ZARAZENI_NA_FAK': 'faculty_inclusion',
        'F_PREDM_DODAVATELSKE_PRACOVISTE': 'supplier_workplace',
        'F_PREDM_KONTAKTNI_OSOBA': 'contact_person',
        'F_PREDM_UCITELE': 'teachers',
        'F_PREDM_INFOUCITELE': 'teacher_info',
        'F_PREDM_SEMSKPOCET': 'semester_count',
        'F_PREDM_PREDPOKLADY': 'prerequisites',
        'F_PREDM_TEXTPREDPOKLADY': 'prerequisites_text',
        'F_PREDM_TEXTPREDPOKLADY_ANGL': 'prerequisites_text_en',
        'F_PREDM_LIMITMAX': 'max_limit',
        'F_PREDM_LIMITMAX_POZN': 'max_limit_notes',
        'F_PREDM_OBORY': 'fields_of_study',
        'F_PREDM_FORMA_STUDIA': 'study_form',
        'F_PREDM_TYP_STUDIA': 'study_type',
        'F_PREDM_ROZSAH': 'scope_1',
        'F_PREDM_ROZSAHY': 'scope',
        'F_PREDM_VYUKAPROBIHA': 'schedule',
        'F_PREDM_VYUKAPROBIHA_POZN': 'schedule_notes',
        'F_PREDM_VYPISUJESE': 'is_listed',
        'F_PREDM_VYPSAN': 'is_offered',
        'F_PREDM_ROZVRH': 'schedule_details',
        'F_PREDM_DOSTUPNOST': 'availability',
        'F_PREDM_ATRIBUTY': 'attributes',
        'F_PREDM_HODNATR': 'attribute_abbreviation',
        'F_PREDM_CILEPREDMETU': 'goals',
        'F_PREDM_CILEPREDMETU_ANGL': 'goals_en',
        'F_PREDM_OSNOVA': 'outline',
        'F_PREDM_OSNOVA_ANGL': 'outline_en',
        'F_PREDM_METODYHODNOCENI': 'evaluation_methods',
        'F_PREDM_METODYHODNOCENI_ANGL': 'evaluation_methods_en',
        'F_PREDM_VYUKOVEMETODY': 'teaching_methods',
        'F_PREDM_VYUKOVEMETODY_ANGL': 'teaching_methods_en',
        'F_PREDM_VYSTUPYZUCENI': 'learning_outcomes',
        'F_PREDM_VYSTUPYZUCENI_ANGL': 'learning_outcomes_en',
        'F_PREDM_SYLLIT': 'syllabus',
        'F_PREDM_NABIZETMIMOOBORY': 'offer_outside_fields',
        'F_PREDM_POZN': 'notes',
        'F_PREDM_NAVAZUJICI': 'follow_up',
        'F_PREDM_POCET_ZAREG': 'registered_count',
        'F_PREDM_POCET_POUZE_ZAREG': 'registered_only_count',
        'F_PREDM_POCET_ZAPS': 'enrolled_count',
        'F_PREDM_POCET_ZAPS_FORMA': 'enrolled_form_count',
        'F_PREDM_POCET_POUZE_ZAPS': 'enrolled_only_count',
        'F_PREDM_POCET_USP': 'successful_count',
        'F_PREDM_POCET_UZN': 'recognized_count',
        'F_PREDM_PRUMER': 'average_grade',
        'F_PREDM_POCET_HODN_A': 'grade_a_count',
        'F_PREDM_POCET_HODN_B': 'grade_b_count',
        'F_PREDM_POCET_HODN_C': 'grade_c_count',
        'F_PREDM_POCET_HODN_D': 'grade_d_count',
        'F_PREDM_POCET_HODN_E': 'grade_e_count',
        'F_PREDM_POCET_HODN_F': 'grade_f_count',
        'F_PREDM_POCET_HODN_P': 'grade_p_count',
        'F_PREDM_POCET_HODN_N': 'grade_n_count',
        'F_PREDM_POCET_HODN_M': 'grade_m_count',
        'F_PREDM_POCET_HODN_Z': 'grade_z_count',
        'F_PREDM_POCET_ZKOUS': 'exam_count',
        'F_PREDM_POCET_ZAPS_SEMSKUP': 'semester_group_enrolled',
        'F_PREDM_POCET_ZAREG_MATFAK': 'math_faculty_registered',
        'F_PREDM_POCET_ZAPS_MATFAK': 'math_faculty_enrolled',
        'F_PREDM_POCET_USP_MATFAK': 'math_faculty_successful',
        'F_PREDM_POCET_ZAREG_CIZIFAK': 'foreign_faculty_registered',
        'F_PREDM_POCET_ZAPS_CIZIFAK': 'foreign_faculty_enrolled',
        'F_PREDM_POCET_USP_CIZIFAK': 'foreign_faculty_successful',
        'F_PREDM_POCET_ZAREG_FAK': 'faculty_registered',
        'F_PREDM_POCET_ZAPS_FAK': 'faculty_enrolled',
        'F_PREDM_POCET_USP_FAK': 'faculty_successful',
        'F_PREDM_POCET_USP_MO': 'mo_successful',
        'F_PREDM_POCET_USP_CO': 'co_successful',
        'F_PREDM_ANKETA_VYRAZEN': 'survey_cancelled',
        'F_PREDM_ZVEREJNENI_POHLAVI': 'gender_publication',
    }

    courses = []
    
    for i, course_content in enumerate(course_matches):
        try:
            # Parse the course content - it's in format "field": """ value """
            data = {}
            
            # Extract field-value pairs using regex
            field_pattern = r'"([^"]+)":\s*"""\s*([^"]*)\s*"""'
            field_matches = re.findall(field_pattern, course_content, re.DOTALL)
            
            for field_name, field_value in field_matches:
                # Map the prezentator field to our model field
                if field_name in field_mapping:
                    model_field = field_mapping[field_name]
                    data[model_field] = field_value.strip() if field_value.strip() else None
            
            # Process numeric fields
            if 'credits' in data and data['credits']:
                try:
                    data['credits'] = int(data['credits'])
                except ValueError:
                    data['credits'] = 0
            
            if 'credits_count' in data and data['credits_count']:
                try:
                    data['credits_count'] = int(data['credits_count'])
                except ValueError:
                    data['credits_count'] = None
            
            if 'credits_study' in data and data['credits_study']:
                try:
                    data['credits_study'] = int(data['credits_study'])
                except ValueError:
                    data['credits_study'] = None
            
            # Process other numeric fields
            numeric_fields = [
                'registered_count', 'registered_only_count', 'enrolled_count',
                'enrolled_form_count', 'enrolled_only_count', 'successful_count',
                'recognized_count', 'grade_a_count', 'grade_b_count', 'grade_c_count',
                'grade_d_count', 'grade_e_count', 'grade_f_count', 'grade_p_count',
                'grade_n_count', 'grade_m_count', 'grade_z_count', 'exam_count',
                'semester_group_enrolled', 'math_faculty_registered', 'math_faculty_enrolled',
                'math_faculty_successful', 'foreign_faculty_registered', 'foreign_faculty_enrolled',
                'foreign_faculty_successful', 'faculty_registered', 'faculty_enrolled',
                'faculty_successful', 'mo_successful', 'co_successful'
            ]
            
            for field in numeric_fields:
                if field in data and data[field]:
                    try:
                        data[field] = int(data[field])
                    except ValueError:
                        data[field] = None
            
            # Process float fields
            if 'average_grade' in data and data['average_grade']:
                try:
                    data['average_grade'] = float(data['average_grade'])
                except ValueError:
                    data['average_grade'] = None
            
            # Create course object with only the fields that exist in our model
            course_data = {}
            for key, value in data.items():
                if hasattr(Course, key):
                    course_data[key] = value
            
            # Ensure required fields are present
            if 'course_code' not in course_data or not course_data['course_code']:
                print(f"Skipping course {i+1}: missing course_code")
                continue
            
            if 'course_name' not in course_data or not course_data['course_name']:
                print(f"Skipping course {i+1}: missing course_name")
                continue
            
            try:
                course = Course(**course_data)
                courses.append(course)
            except Exception as e:
                print(f"Error creating course {data.get('course_code', 'unknown')}: {e}")
                continue
                
        except Exception as e:
            print(f"Error processing course {i+1}: {e}")
            continue

    print(f"Successfully parsed {len(courses)} courses")
    return courses


def save_courses_to_database(courses):
    """Save parsed courses to the database"""
    db = SessionLocal()
    try:
        # Clear existing courses
        db.query(Course).delete()
        
        # Add new courses
        for course in courses:
            db.add(course)
        
        db.commit()
        print(f"Successfully saved {len(courses)} courses to database")
    except Exception as e:
        print(f"Error saving courses to database: {e}")
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    courses = parse_courses()
    print(f"Parsed {len(courses)} courses")
    
    # Save to database
    save_courses_to_database(courses)
    
    # Print first 3 courses as examples
    for idx, course in enumerate(courses[:3], 1):
        print(f"\nCourse #{idx}:")
        for attr, value in vars(course).items():
            if attr.startswith('_sa_'):
                continue
            print(f"  {attr}: {value}")
        print('-' * 40)

