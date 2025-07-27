import os
from lxml import etree
from app.db.models import Course
from pathlib import Path


def latest_xml_file_export():
    base_dir = os.path.dirname(__file__)
    folder = Path(os.path.join(base_dir, '../subject_generator/prezentator_outputs'))
    files = [f for f in folder.glob('prezentator-output-*.xml') if f.is_file()]

    latest_file = max(files, key=lambda f: f.name)
    return latest_file


def parse_courses():
    parser = etree.XMLParser(recover=True)
    tree = etree.parse(str(latest_xml_file_export()), parser)
    root = tree.getroot()

    table = root if root.tag == 'TABLE' else root.find('.//TABLE')
    rows = table.findall('TR')
    if not rows:
        return []

    headers = [th.text.strip() if th.text else '' for th in rows[0].findall('TH')]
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
    for row in rows[1:]:
        cells = row.findall('TD')

        # Pad missing cells with empty elements (empty string)
        if len(cells) < len(headers):
            # Create empty <TD> placeholders for missing cells
            # Here just add empty strings to keep data aligned
            cells += [''] * (len(headers) - len(cells))

        data = {}
        for header, cell in zip(headers, cells):
            key = header_map.get(header)
            if key:
                # If cell is an Element, get text; if string (padded), use directly
                if isinstance(cell, str):
                    text = cell
                else:
                    text = ''.join(cell.itertext()).strip()
                data[key] = text if text else None  # Use None for empty cells

        credits = data.get('credits')
        if credits:
            try:
                data['credits'] = int(credits)
            except ValueError:
                data['credits'] = 0
        else:
            data['credits'] = 0

        course = Course(**data)
        courses.append(course)

    return courses

courses = parse_courses()
print(len(courses))
for idx, course in enumerate(courses[:5], 1):
    print(f"Course #{idx}:")
    for attr, value in vars(course).items():
        if attr.startswith('_sa_'):
            continue
        print(f"  {attr}: {value}")
    print('-' * 40)

