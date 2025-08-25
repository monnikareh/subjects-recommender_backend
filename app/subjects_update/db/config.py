import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Database Configuration - PostgreSQL only
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
DB_NAME = os.getenv("DB_NAME", "university_db")

# Construct PostgreSQL database URL
DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# Environment
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
