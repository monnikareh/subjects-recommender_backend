import os
import re
from app.db.models import Course
from pathlib import Path


def latest_xml_file_export():
    base_dir = os.path.dirname(__file__)
    folder = Path(os.path.join(base_dir, '../subject_generator/prezentator_outputs'))
    files = [f for f in folder.glob('prezentator-output-*.xml') if f.is_file()]

    latest_file = max(files, key=lambda f: f.name)
    return latest_file


def parse_courses():
    xml_file = latest_xml_file_export()
    
    # Read the file content
    with open(xml_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extract all TR elements using regex
    tr_pattern = r'<TR[^>]*>(.*?)</TR>'
    tr_matches = re.findall(tr_pattern, content, re.DOTALL)
    
    if not tr_matches:
        print("No TR elements found")
        return []
    
    # Extract headers from the first TR
    header_tr = tr_matches[0]
    th_pattern = r'<TH[^>]*>(.*?)</TH>'
    th_matches = re.findall(th_pattern, header_tr, re.DOTALL)
    
    headers = [th.strip() for th in th_matches]
    
    header_map = {
        'Kód': 'course_code',
        'Fakulta': 'faculty',
        'Název': 'course_name',
        'Název (AJ)': 'course_name_en',
        'Období typ': 'semester',
        'Kredity': 'credits',
        'Ukončení': 'completion',
        'Předpoklady': 'prerequisites',
        'Obory': 'fields_of_study',
        'Forma studia': 'study_form',
        'Typ studia': 'study_type',
        'Rozsah 1': 'scope_1',
        'Rozsahy': 'scope',
        'Výuka probíhá': 'schedule',
        'Pozn. k výuce': 'schedule_notes',
        'Atributy': 'attributes',
        'Cíle předmětu': 'goals',
        'Text předpoklady': 'prerequisites_text',
        'Metody hodnocení': 'evaluation_methods',
        'Výukové metody': 'teaching_methods',
        'Výstupy z učení': 'learning_outcomes',
        'Nabízet mimo obory': 'offer_outside_fields',
        'Navazující': 'follow_up',
    }

    courses = []
    
    # Process data rows (skip header row)
    for tr_content in tr_matches[1:]:
        # Extract TD elements
        td_pattern = r'<TD[^>]*>(.*?)</TD>'
        td_matches = re.findall(td_pattern, tr_content, re.DOTALL)
        
        if len(td_matches) < len(headers):
            continue
        
        if len(td_matches) != len(headers):
            while len(td_matches) < len(headers):
                td_matches.append('')
            # Truncate if too many cells
            td_matches = td_matches[:len(headers)]

        data = {}
        for header, cell_content in zip(headers, td_matches):
            key = header_map.get(header)
            if key:
                text = re.sub(r'<[^>]+>', '', cell_content).strip()
                data[key] = text if text else None

        credits = data.get('credits')
        if credits:
            try:
                if '+' in credits:
                    credits = int(credits.split('+')[0]) + int(credits.split('+')[1])
                data['credits'] = int(credits)
            except ValueError:
                data['credits'] = 0
        else:
            data['credits'] = 0

        course_data = {}
        for key, value in data.items():
            if hasattr(Course, key):
                course_data[key] = value
        
        try:
            course = Course(**course_data)
            courses.append(course)
        except Exception as e:
            print(f"Error creating course {data.get('course_code', 'unknown')}: {e}")
            continue

    return courses


if __name__ == "__main__":
    courses = parse_courses()
    print(f"Parsed {len(courses)} courses")
    
    # Print first 3 courses as examples
    for idx, course in enumerate(courses[:247], 1):
        print(f"\nCourse #{idx}:")
        for attr, value in vars(course).items():
            if attr.startswith('_sa_'):
                continue
            print(f"  {attr}: {value}")
        print('-' * 40)

