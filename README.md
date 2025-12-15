# Courses Recommendation System Backend

A FastAPI-based REST API for managing university courses, analyzing T-shape profiles and providing course recommendations for students.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [API Documentation](#api-documentation)
- [Deployment](#deployment)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)

## Overview

The Subjects Recommender Backend is an intelligent course recommendation system designed for university students. It provides:

- **Course Management**: Comprehensive course data with 85+ fields including teachers, guarantors, enrollment statistics, and academic details
- **Course Categorisation**: Automatic categorisation using BERTopic and LLM-based category mapping
- **T-Shape Analysis**: Analyse student profiles to determine depth (specialization) and breadth (general knowledge) across categories
- **Recommendations**: T-shape-based course recommendations using linear optimization and semantic similarity

## Features

### Core Functionality

- **Enhanced Course Management**: Comprehensive course data including teachers, guarantors, enrollment statistics, and more
- **Course Categorization**: Automatic categorization using:
  - BERTopic for topic modeling
  - LLM-based category name mapping (Gemini, CERIT-SC Chat AI)
  - Manual category assignment support
- **T-Shape Analysis**: Analyse student course history to determine:
  - Depth categories (specialization areas)
  - Breadth categories (general knowledge areas)
  - Category percentages and credit distribution
  - Dynamic threshold computation
- **Recommendations**: Course recommendations based on T-shape profiles using:
  - Semantic similarity matching using sentence transformers
  - Category-based targeting (depth and breadth)
  - Sentence-to-category mapping using LLM services
  - Dynamic credits allocation
  - Linear optimization course selection


### API Endpoints

#### Core Endpoints

- `GET /` - API information and available endpoints
- `GET /courses` - Get all courses with pagination and filtering
- `GET /courses/{course_code}` - Get specific course by code
- `GET /search` - Basic text search with filters
- `GET /courses/advanced-search` - Advanced multi-criteria search
- `GET /faculties` - Get list of all faculties
- `GET /categories` - Get list of all course categories
- `GET /roles` - Get role templates with depth/breadth categories

#### Recommendation Endpoints

- `POST /recommendations/simple` - Create recommendation task (returns task ID)
- `GET /recommendations/status/{task_id}` - Get recommendation task status and results
- `POST /cancel/{task_id}` - Cancel a running task

#### T-Shape Analysis

- `POST /tshape/analyze` - Analyse T-shape profile from subjects/courses

#### Feedback

- `POST /feedback` - Submit feedback
- `GET /feedback` - Get all feedback entries
- `GET /feedback/{feedback_id}` - Get specific feedback
- `DELETE /feedback/{feedback_id}` - Delete feedback

#### Scheduler Management

- `GET /scheduler/status` - Get scheduler status and scheduled jobs
- `POST /scheduler/trigger-cleanup` - Manually trigger cleanup job
- `POST /scheduler/trigger-cache-refresh` - Manually trigger embeddings cache refresh

#### Data Updates

- `POST /subjects/update` - Update course data from IS MUNI (background task)

### Query Parameters

#### Basic Search (`/search`)
- **q**: Text search query (required)
- **faculty**: Filter by faculty
- **semester**: Filter by semester
- **min_credits/max_credits**: Credit range filtering
- **category**: Filter by category
- **limit**: Maximum number of results

#### Advanced Search (`/courses/advanced-search`)
- **q**: Text search query (optional)
- **faculty**: Filter by faculty
- **semester**: Filter by semester
- **min_credits/max_credits**: Credit range filtering
- **teacher**: Filter by teacher name
- **guarantor**: Filter by guarantor name
- **study_form**: Filter by study form
- **study_type**: Filter by study type
- **completion**: Filter by completion type
- **category**: Filter by category
- **limit**: Maximum number of results

## Architecture

The system is built with a modular architecture:

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Application                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ REST API     │  │ Background   │  │ Task Manager │   │
│  │ Endpoints    │  │ Scheduler    │  │              │   │
│  └──────────────┘  └──────────────┘  └──────────────┘   │
└─────────────────────────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
┌───────▼──────┐  ┌───────▼──────┐  ┌───────▼──────┐
│ Recommender  │  │ T-Shape      │  │ Courses      │
│ Module       │  │ Generator    │  │ Categorizer  │
│              │  │              │  │              │
│ • Embeddings │  │ • Analysis   │  │ • BERTopic   │
│ • FAISS      │  │ • Templates  │  │ • LLM Mapping│
│ • Linear opt.│  │ • Categories │  │              │
└───────┬──────┘  └───────┬──────┘  └───────┬──────┘
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
                  ┌───────▼──────┐
                  │  PostgreSQL  │
                  │   Database   │
                  └──────────────┘
```

### Key Components

1. **Subjects Update** (`app/courses_update/`)
   - Data extraction from IS MUNI
   - XML processing
   - Database updates

2. **Courses Categorizer** (`app/courses_categorizer/`)
   - BERTopic topic modeling
   - LLM-based category mapping
   - Manual category assignment

3. **T-Shape Generator** (`app/tshape_generator/`)
   - T-shape profile analysis
   - Depth and breadth calculation
   - Role templates management
   - Category percentage analysis

4. **Recommender Module** (`app/recommender/`)
   - Semantic embeddings using SentenceTransformers
   - FAISS vector database for similarity search
   - Linear optimization for course selection
   - Category-based targeting

5. **Task Manager** (`app/task_manager.py`)
   - Background task management
   - Task status tracking
   - Asynchronous processing

## Installation

### Prerequisites

- Python 3.13+
- PostgreSQL database
- Docker (optional, for containerized deployment)
- Kubernetes (for production deployment)

### Local Development Setup

1. **Clone or copy the repository (the repository is not public):**
```bash
git clone repository-url
cd subjects-recommender_backend
```

2. **Create a virtual environment:**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **Set up environment variables:**
Create a `.env` file in the project root:
```bash
# Database
DATABASE_URL=postgresql://user:password@localhost:5432/db

# Environment
ENVIRONMENT=development

# IS MUNI Credentials (optional, for data generation)
ISCREDS_COOKIE=your_cookie_here
ISSESSION_ISCREDS_COOKIE=your_session_cookie_here

# AI Services (optional, for LLM-based features)
GEMINI_API_KEY=your_gemini_key
OPENAI_API_KEY=your_openai_key
E_INFRA_API_TOKEN=your_cerit_token
```

5. **Initialize the database:**
```bash
# Create tables
python -c "from app.db.database import create_tables; create_tables()"

```

## Configuration

### Environment Variables

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `DATABASE_URL` | PostgreSQL connection string | Yes | - |
| `ENVIRONMENT` | Environment (development/production) | No | development |
| `HOST` | Server host | No | 0.0.0.0 |
| `PORT` | Server port | No | 8080 |
| `ISCREDS_COOKIE` | IS MUNI authentication cookie | For updates | - |
| `ISSESSION_ISCREDS_COOKIE` | IS MUNI session cookie | For updates | - |
| `GEMINI_API_KEY` | Google Gemini API key | For LLM features | - |
| `OPENAI_API_KEY` | OpenAI API key | For LLM features | - |
| `E_INFRA_API_TOKEN` | CERIT-SC Chat AI API token | For LLM features | - |

## Running the Application

### Development Mode

```bash
python run.py
```

The application will start with auto-reload enabled. Access the API at:
- **API**: http://localhost:8080
- **Interactive Docs**: http://localhost:8080/docs
- **ReDoc**: http://localhost:8080/redoc

### Production Mode

```bash
ENVIRONMENT=production python run.py
```

Or using uvicorn directly:
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8080 --workers 4
```

### Docker

Build the image:
```bash
docker build -t subjects-recommender-backend .
```

Run the container:
```bash
docker run -p 8080:8080 \
  -e DATABASE_URL=postgresql://user:pass@host:5432/db \
  -e ENVIRONMENT=production \
  subjects-recommender-backend
```

## API Documentation

Once the application is running, you can access:

- **Interactive API docs (Swagger UI)**: http://localhost:8080/docs
- **ReDoc documentation**: http://localhost:8080/redoc
- **OpenAPI schema**: http://localhost:8080/openapi.json

### Example API Calls

#### Get Course Recommendations

```bash
curl -X POST "http://localhost:8080/recommendations/simple" \
  -H "Content-Type: application/json" \
  -d '{
    "depth_categories": ["Machine Learning", "Data Science"],
    "breadth_categories": ["Software Engineering", "Databases"],
    "max_credits": 30,
    "faculty": "FI"
  }'
```

## Deployment

### Production Deployment on CERIT-SC Kubernetes

The application is deployed on the **CERIT-SC Kubernetes** container orchestration platform, which is built on the **Kubernetes** orchestrator and uses **Docker** container images.
The platform relies on the **Rancher Kubernetes** distribution, offering a management interface through the [Rancher dashboard](https://rancher.cloud.e-infra.cz/dashboard).

#### Deployment Architecture

The system is deployed with the following components:

1. **Database**: PostgreSQL database managed using a cloud-native PostgreSQL operator
   - Access for development and administration performed through eduVPN

2. **Backend API**: FastAPI application deployed as a Kubernetes Deployment
   - **URL**: https://recommender-api.dyn.cloud.e-infra.cz/docs

3. **Frontend**: Separate Kubernetes Deployment
   - **URL**: https://recommender.dyn.cloud.e-infra.cz/

#### Key Deployment Details

- **Container Registry**: Application container images are stored and managed in the **Harbor** registry ([https://cerit.io/harbor/projects](https://cerit.io/harbor/projects))
- **Persistent Storage**: Each component uses Persistent Volume Claims (PVCs) because the cluster's file system at CERIT-SC Kubernetes is read-only, making PVCs necessary for storing generated files and caching

#### Kubernetes Manifests

Kubernetes deployment configurations are located in the `kubernetes/` directory:

- `kubernetes/recommender/deployment.yaml` - Backend API deployment
- `kubernetes/recommender/service.yaml` - Backend service
- `kubernetes/recommender/ingress.yaml` - Ingress configuration
- `kubernetes/recommender/pvc.yml` - Persistent volume claims
- `kubernetes/recommender-db/` - Database deployment configurations

#### Deployment Process
The `podman.sh` script builds the application container images, tags them appropriately, and pushes them to the **Harbor** container registry.

## Project Structure

```
subjects-recommender_backend/
├── app/
│   ├── api.py                    # FastAPI application and endpoints
│   ├── api_models.py             # Pydantic models for API
│   ├── task_manager.py           # Background task management
│   ├── logger_definition.py      # Logging configuration
│   │
│   ├── db/                       # Database layer
│   │   ├── database.py           # Database connection and session management
│   │   ├── models.py             # SQLAlchemy models
│   │   └── db_tests.py           # Database tests
│   │
│   ├── recommender/              # Recommendation engine
│   │   ├── recommender.py        # Main recommendation logic
│   │   ├── embedder.py           # Embeddings and FAISS management
│   │   └── generate_keywords.py  # Keyword extraction              
│   │
│   ├── tshape_generator/         # T-shape analysis
│   │   ├── tshape_generator.py   # T-shape computation
│   │   ├── tshape.py             # T-shape utilities
│   │   └── tshape_templates/     # Role templates (JSON files)
│   │
│   ├── courses_categorizer/      # Course categorization
│   │   ├── bertopic_categorizer.py      # BERTopic implementation
│   │   ├── bertopic_category_renamer.py # LLM-based renaming
│   │   ├── category_assigner_new_courses.py
│   │   ├── manual_labels_fi.py   # Manual category labels
│   │   ├── update_categories.py  # Category update logic
│   │   └── outputs/              # Category mapping outputs
│   │
│   └── courses_update/           # Data ingestion
│       ├── data_processor.py     # XML parsing and processing
│       └── update_subjects.py    # Subject update logic
│
├── kubernetes/                   # Kubernetes deployment manifests
│   ├── recommender/
│   │   ├── deployment.yaml
│   │   ├── service.yaml
│   │   ├── ingress.yaml
│   │   └── pvc.yml
│   └── recommender-db/
│
├── run.py                        # Application entry point
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Docker image definition
└── README.md                     # This file
```

## Dependencies

### Core Framework
- **FastAPI** (0.119.1): Modern web framework for building APIs
- **Uvicorn** (0.38.0): ASGI server
- **SQLAlchemy** (2.0.44): SQL toolkit and ORM
- **Pydantic**: Data validation

### Machine Learning & NLP
- **sentence-transformers** (3.4.0): Semantic embeddings
- **transformers** (4.57.1): Hugging Face transformers
- **bertopic** (0.15.0): Topic modeling
- **faiss-cpu** (1.12.0): Vector similarity search
- **torch** (2.7.0): PyTorch for ML models
- **scikit-learn** (1.7.2): Machine learning utilities

### Data Processing
- **pandas** (2.3.3): Data manipulation
- **numpy** (2.2.0): Numerical computing
- **beautifulsoup4** (4.14.2): HTML/XML parsing

### Optimization
- **PuLP** (3.3.0): Linear programming for linear optimization

### Scheduling
- **APScheduler** (3.11.0): Background job scheduling

### Database
- **psycopg2-binary** (2.9.11): PostgreSQL adapter
- **python-dotenv** (1.1.1): Environment variable management

See `requirements.txt` for the complete list of dependencies.

## Contributing

This is a Master's thesis project. For questions or contributions, please contact the author.

## Author

**Monika Reháková**

- LinkedIn: [Monika Reháková](https://www.linkedin.com/in/monika-reh%C3%A1kov%C3%A1-328896246/)

## License

This project is part of a Master's thesis at Masaryk University.