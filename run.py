#!/usr/bin/env python3
"""
Simple script to run the FastAPI application
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.api:app",
        host="0.0.0.0",
        port=8080,
        reload=True,
        reload_excludes=[".venv/*"],
        log_level="info"
    )
