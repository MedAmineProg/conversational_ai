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

class KnowledgeBase(Base):
    __tablename__ = 'knowledge_base'

    id = Column(Integer, primary_key=True)
    topic = Column(String(255), nullable=False, unique=True) # e.g., 'services_overview', 'product_x_support'
    question_keywords = Column(Text, nullable=True) # Comma-separated keywords to help match queries
    answer = Column(Text, nullable=False)
    last_updated = Column(DateTime, default=datetime.utcnow, nullable=False)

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
                BusinessHours(day_of_week=0, open_time="09:00", close_time="17:00"), # Monday
                BusinessHours(day_of_week=1, open_time="09:00", close_time="17:00"), # Tuesday
                BusinessHours(day_of_week=2, open_time="09:00", close_time="18:00"), # Wednesday (extended)
                BusinessHours(day_of_week=3, open_time="09:00", close_time="17:00"), # Thursday
                BusinessHours(day_of_week=4, open_time="10:00", close_time="16:00"), # Friday (shorter)
                BusinessHours(day_of_week=5, open_time="00:00", close_time="00:00", is_closed=True), # Saturday
                BusinessHours(day_of_week=6, open_time="00:00", close_time="00:00", is_closed=True)  # Sunday
            ]
            session.add_all(default_hours)
            # Add a special holiday closure
            session.add(BusinessHours(day_of_week=0, open_time="00:00", close_time="00:00", is_closed=True)) # Example: Closed next Monday for a holiday - you'd make this dynamic or specific
        
        # Add default staff members if none exist
        if session.query(StaffStatus).count() == 0:
            default_staff = [
                StaffStatus(staff_member="Alice (Support Specialist)", is_available=True),
                StaffStatus(staff_member="Bob (Sales Representative)", is_available=False),
                StaffStatus(staff_member="Carol (General Queries)", is_available=True)
            ]
            session.add_all(default_staff)

        # Add sample knowledge base entries if none exist
        if session.query(KnowledgeBase).count() == 0:
            knowledge_entries = [
                KnowledgeBase(
                    topic="services_overview", 
                    question_keywords="services, what do you do, offerings",
                    answer="We offer a range of services including consulting, software development, and technical support. Could you tell me more about what you're interested in?"
                ),
                KnowledgeBase(
                    topic="product_x_support", 
                    question_keywords="product x, support, help, technical assistance",
                    answer="Yes, we provide technical support for Product X. You can reach our dedicated support team via email at support@example.com or by asking me to connect you."
                ),
                KnowledgeBase(
                    topic="pricing_information",
                    question_keywords="pricing, cost, how much",
                    answer="For detailed pricing information, please visit our website at example.com/pricing or let me know if you'd like to speak to a sales representative."
                ),
                KnowledgeBase(
                    topic="location_info",
                    question_keywords="location, address, where are you",
                    answer="Our main office is located at 123 Main Street, Anytown. We also have remote teams serving clients globally."
                )
            ]
            session.add_all(knowledge_entries)
        
        session.commit()
        print("Database setup completed successfully with synthetic data.")
        
    except Exception as e:
        print(f"Error during database setup: {e}")
        session.rollback()
        raise
    finally:
        session.close()

if __name__ == "__main__":
    setup_database()