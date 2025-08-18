# Subjects Recommender API

A FastAPI-based REST API for managing and searching university courses/subjects data.

## Features

- **Course Management**: CRUD operations for university courses
- **Advanced Search**: Search courses by name, description, faculty, semester, and credits
- **Filtering**: Filter courses by various criteria
- **Statistics**: Get overview statistics about the course database
- **RESTful API**: Clean, documented API endpoints

## API Endpoints

### Core Endpoints

- `GET /` - API information and available endpoints
- `GET /courses` - Get all courses with pagination and filtering
- `GET /courses/{course_code}` - Get specific course by code
- `GET /search` - Search courses with advanced filters
- `GET /faculties` - Get list of all faculties
- `GET /semesters` - Get list of all semesters
- `GET /stats` - Get database statistics

### Query Parameters

- **Pagination**: `skip` and `limit` for paginated results
- **Filtering**: `faculty`, `semester`, `min_credits`, `max_credits`
- **Search**: `q` for text search in course names and descriptions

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

3. Ensure the database is populated:
```bash
python -m app.db.database
```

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

### Get all courses
```bash
curl "http://localhost:8000/courses?limit=10"
```

### Search for courses
```bash
curl "http://localhost:8000/search?q=programming&faculty=Informatika&min_credits=3"
```

### Get course by code
```bash
curl "http://localhost:8000/courses/BI-AAG"
```

### Get statistics
```bash
curl "http://localhost:8000/stats"
```

## Database Schema

The application uses SQLite with the following main table:

- **courses**: Contains course information including code, name, faculty, credits, prerequisites, etc.

## Development

The project structure:
```
app/
├── api.py              # FastAPI application and endpoints
├── main.py             # Entry point for running the app
├── db/
│   ├── database.py     # Database connection and session management
│   ├── models.py       # SQLAlchemy models
│   └── data_processor.py # XML parsing and data processing
└── subject_generator/  # Course data source files
```

## Dependencies

- **FastAPI**: Modern web framework for building APIs
- **SQLAlchemy**: SQL toolkit and ORM
- **Uvicorn**: ASGI server for running FastAPI
- **Pydantic**: Data validation using Python type annotations

## License

[Add your license information here]
