from sqlalchemy import (
    create_engine
)
from sqlalchemy.orm import sessionmaker

from app.db.data_processor import parse_courses
from app.db.models import Base

courses = parse_courses("courses.xml")
engine = create_engine("sqlite:///courses.db")
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)
session = Session()

session.add_all(courses)
session.commit()
print(f"Inserted {len(courses)} courses into the database.")