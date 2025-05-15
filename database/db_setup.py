from sqlalchemy import create_engine, Column, Integer, String, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import os

# Create the base class for declarative models
Base = declarative_base()

# Define SQLAlchemy models
class StaffStatus(Base):
    __tablename__ = 'staff_status'
    
    id = Column(Integer, primary_key=True)
    staff_member = Column(String(100), nullable=False)
    is_available = Column(Boolean, default=True, nullable=False)
    last_updated = Column(DateTime, default=datetime.utcnow, nullable=False)

class CallLog(Base):
    __tablename__ = 'call_logs'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    client_intent = Column(String(50))
    staff_available = Column(Boolean)
    response_given = Column(Text)
    audio_file_path = Column(String(255))  # Optional: path to stored audio file

class BusinessHours(Base):
    __tablename__ = 'business_hours'
    
    id = Column(Integer, primary_key=True)
    day_of_week = Column(Integer, nullable=False)  # 0=Monday, 6=Sunday
    open_time = Column(String(5), nullable=False)  # Format: "09:00"
    close_time = Column(String(5), nullable=False)  # Format: "17:00"
    is_closed = Column(Boolean, default=False)  # For holidays or special closures

# Database connection and session management
DATABASE_URL = "sqlite:///./database/assistant_data.db"

def get_engine():
    return create_engine(DATABASE_URL)

def get_session():
    engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()

def setup_database():
    """Create all tables and initialize with default data if needed."""
    engine = get_engine()
    
    # Create all tables
    Base.metadata.create_all(engine)
    
    # Get a session for adding initial data
    session = get_session()
    
    try:
        # Add default business hours if none exist
        if session.query(BusinessHours).count() == 0:
            default_hours = [
                BusinessHours(day_of_week=i, open_time="09:00", close_time="17:00", is_closed=(i >= 5))
                for i in range(7)  # 0-6 for Monday-Sunday
            ]
            session.add_all(default_hours)
        
        # Add a default staff member if none exist
        if session.query(StaffStatus).count() == 0:
            default_staff = StaffStatus(
                staff_member="default_agent",
                is_available=True
            )
            session.add(default_staff)
        
        session.commit()
        print("Database setup completed successfully.")
        
    except Exception as e:
        print(f"Error during database setup: {e}")
        session.rollback()
        raise
    finally:
        session.close()

if __name__ == "__main__":
    setup_database()