# Subjects Recommender API

A FastAPI-based REST API for managing and searching university courses/subjects data with enhanced data structure and advanced search capabilities.

## Features

- **Enhanced Course Management**: Comprehensive course data including teachers, guarantors, enrollment statistics, and more
- **Advanced Search**: Multi-criteria search with filters for teachers, guarantors, study forms, and completion types
- **Comprehensive Data**: Extended course information including learning outcomes, evaluation methods, and enrollment statistics
- **Filtering & Pagination**: Advanced filtering by various criteria with pagination support
- **Statistics**: Detailed overview statistics about courses, teachers, and enrollment data
- **RESTful API**: Clean, documented API endpoints with OpenAPI specification

## What's New in This Update

### Enhanced Data Model
The course data model has been significantly expanded to include all 85 fields from the new prezentator output structure:

- **Course Management**: Guarantor, teachers, contact person, supplier workplace
- **Academic Details**: Teaching language, course outlines, learning outcomes in multiple languages
- **Enrollment Statistics**: Registration counts, enrollment data, success rates
- **Grade Distribution**: Detailed breakdown of student performance (A-F, P, N, M, Z grades)
- **Faculty-specific Data**: Separate statistics for different faculties and study programs
- **Schedule Information**: Detailed scheduling and availability information

### New API Endpoints
- `/courses/advanced-search` - Multi-criteria course search
- `/teachers` - List of all course teachers
- `/guarantors` - List of all course guarantors
- Enhanced `/stats` endpoint with comprehensive statistics

### Improved Search Capabilities
- Search across multiple languages (Czech, English)
- Filter by teachers, guarantors, study forms, and completion types
- Enhanced text search in course descriptions, learning outcomes, and outlines

## API Endpoints

### Core Endpoints

- `GET /` - API information and available endpoints
- `GET /courses` - Get all courses with pagination and filtering
- `GET /courses/{course_code}` - Get specific course by code
- `GET /search` - Basic text search with filters
- `GET /courses/advanced-search` - Advanced multi-criteria search
- `GET /faculties` - Get list of all faculties
- `GET /semesters` - Get list of all semesters
- `GET /teachers` - Get list of all teachers
- `GET /guarantors` - Get list of all course guarantors
- `GET /stats` - Get comprehensive database statistics

### Query Parameters

#### Basic Search (`/search`)
- **q**: Text search query (required)
- **faculty**: Filter by faculty
- **semester**: Filter by semester
- **min_credits/max_credits**: Credit range filtering
- **limit**: Maximum number of results

#### Advanced Search (`/courses/advanced-search`)
- **q**: Text search query (optional)
- **faculty**: Filter by faculty
- **semester**: Filter by semester
- **min_credits/max_credits**: Credit range filtering
- **teacher**: Filter by teacher name
- **guarantor**: Filter by guarantor name
- **study_form**: Filter by study form (prezenční, kombinovaná, etc.)
- **study_type**: Filter by study type (bakalářský, magisterský, etc.)
- **completion**: Filter by completion type (zk, k, z, etc.)
- **limit**: Maximum number of results

#### Course Listing (`/courses`)
- **skip**: Number of records to skip (pagination)
- **limit**: Maximum number of records to return
- **faculty**: Filter by faculty
- **semester**: Filter by semester

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd subjects-recommender
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables (create `.env` file):
```bash
# IS MUNI Credentials (for data generation)
IS_MREDM_USERNAME=your_username_here
IS_MREDM_PASSWORD=your_password_here
```

4. Ensure the database is populated:
```bash
python -m app.db.data_processor
```

**Note**: The system now automatically uses the latest prezentator output file and processes all 85 available fields.

## Running the Application

### Option 1: Using the run script
```bash
python run.py
```

### Option 2: Using uvicorn directly
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

### Option 3: Using the main module
```bash
python -m app.main
```

## API Documentation

Once the application is running, you can access:

- **Interactive API docs**: http://localhost:8000/docs
- **ReDoc documentation**: http://localhost:8000/redoc
- **OpenAPI schema**: http://localhost:8000/openapi.json

## Example Usage

### Basic course search
```bash
curl "http://localhost:8000/search?q=programming&faculty=FI&min_credits=3"
```

### Advanced search with multiple filters
```bash
curl "http://localhost:8000/courses/advanced-search?q=security&teacher=Novak&study_type=magisterský&completion=zk"
```

### Get course by code
```bash
curl "http://localhost:8000/courses/IA010"
```

### Get comprehensive statistics
```bash
curl "http://localhost:8000/stats"
```

### Get all teachers
```bash
curl "http://localhost:8000/teachers"
```

## Database Schema

The enhanced database includes the following main table structure with all 85 fields from the new prezentator output:

### Core Course Information
- **Basic Details**: course_code, faculty, course_name, semester, credits
- **Academic Info**: completion, prerequisites, fields_of_study, study_form, study_type
- **Schedule**: scope, schedule, schedule_notes

### Enhanced Course Data
- **Management**: guarantor, teachers, contact_person, supplier_workplace
- **Content**: goals, learning_outcomes, evaluation_methods, teaching_methods
- **Multilingual**: course_name_en, goals_en, learning_outcomes_en, etc.
- **Statistics**: enrollment counts, success rates, grade distributions
- **Metadata**: attributes, notes, follow_up courses

### Current Data Status
- **Total Courses**: 390 (increased from 246)
- **Unique Teachers**: 312
- **Unique Guarantors**: 99
- **Courses with Enrollment Data**: 16
- **Semesters Covered**: 2 (podzim 2025, jaro 2026)

## Data Generation

The system supports automatic data generation from IS MUNI using the prezentator system:

1. **Update Input Template**: Modify `app/subject_generator/prezentator-input.txt`
2. **Run Generator**: Execute `python -m app.subject_generator.generator`
3. **Process Data**: Run `python -m app.db.data_processor`
4. **Restart API**: The new data will be automatically available

## Development

The project structure:
```
app/
├── api.py              # FastAPI application and endpoints
├── main.py             # Entry point for running the app
├── db/
│   ├── database.py     # Database connection and session management
│   ├── models.py       # Enhanced SQLAlchemy models
│   └── data_processor.py # XML parsing and data processing
└── subject_generator/  # Course data source files
    ├── generator.py    # Automated data generation from IS MUNI
    └── prezentator-input.txt # Data extraction template
```

## Dependencies

- **FastAPI**: Modern web framework for building APIs
- **SQLAlchemy**: SQL toolkit and ORM
- **Uvicorn**: ASGI server for running FastAPI
- **Pydantic**: Data validation using Python type annotations
- **Selenium**: Web automation for data generation
- **BeautifulSoup**: HTML/XML parsing

## Future Enhancements

- **Real-time Data Updates**: Automated data synchronization
- **Advanced Analytics**: Course popularity trends, success rate analysis
- **Recommendation Engine**: Course suggestions based on student preferences
- **Integration APIs**: Connect with other university systems
- **Mobile App Support**: Optimized endpoints for mobile applications

## License

[Add your license information here]
