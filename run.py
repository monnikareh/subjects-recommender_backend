#!/usr/bin/env python3
"""
Simple script to run the FastAPI application
"""
import os

import uvicorn

from app.db.database import create_tables
from app.subjects_update.update_subjects import update_subjects

if __name__ == "__main__":
    environment = os.environ.get("ENVIRONMENT")
    if environment == "production":
        create_tables()
    uvicorn.run(
        "app.api:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8080")),
        reload=True,
        reload_excludes=[".venv/*"],
        log_level="info"
    )
