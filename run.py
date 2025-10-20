#!/usr/bin/env python3
"""
Simple script to run the FastAPI application
"""
import uvicorn

from app.db.database import create_tables

if __name__ == "__main__":
    create_tables()
    uvicorn.run(
        "app.api:app",
        host="0.0.0.0",
        port=80,
        reload=True,
        reload_excludes=[".venv/*"],
        log_level="info"
    )
