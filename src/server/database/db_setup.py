#!/usr/bin/env python3
"""
Database setup and models for Call Assistant

This module contains SQLAlchemy models and database session management.
"""

from contextlib import contextmanager
from datetime import datetime
from typing import Optional

from sqlalchemy import create_engine, Column, Integer, String, Boolean, DateTime, Text, Time
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

from server.config import get_settings

# Database configuration
DATABASE_URL = get_settings().database_url

# Create engine
engine = create_engine(DATABASE_URL, echo=False)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for models
Base = declarative_base()


class StaffStatus(Base):
    """Model for tracking staff availability status"""
    __tablename__ = 'staff_status'
    
    id = Column(Integer, primary_key=True, index=True)
    staff_member = Column(String(100), unique=True, nullable=False)
    is_available = Column(Boolean, default=False, nullable=False)
    last_updated = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    def __repr__(self):
        return f"<StaffStatus(staff_member='{self.staff_member}', is_available={self.is_available})>"


class CallLog(Base):
    """Model for logging call interactions"""
    __tablename__ = 'call_logs'
    
    id = Column(Integer, primary_key=True, index=True)
    client_intent = Column(String(200), nullable=False)
    staff_available = Column(Boolean, nullable=False)
    response_given = Column(Text, nullable=False)
    audio_file_path = Column(String(500), nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    def __repr__(self):
        return f"<CallLog(id={self.id}, intent='{self.client_intent}', timestamp='{self.timestamp}')>"


class BusinessHours(Base):
    """Model for storing business operating hours"""
    __tablename__ = 'business_hours'
    
    id = Column(Integer, primary_key=True, index=True)
    day_of_week = Column(Integer, nullable=False)  # 0-6 for Monday-Sunday
    open_time = Column(Time, nullable=True)  # None if closed
    close_time = Column(Time, nullable=True)  # None if closed
    is_open = Column(Boolean, default=True, nullable=False)
    
    def __repr__(self):
        return f"<BusinessHours(day={self.day_of_week}, open={self.open_time}, close={self.close_time})>"


class KnowledgeBase(Base):
    """Model for storing knowledge base entries"""
    __tablename__ = 'knowledge_base'
    
    id = Column(Integer, primary_key=True, index=True)
    category = Column(String(100), nullable=False)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    keywords = Column(Text, nullable=True)  # Comma-separated keywords for search
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    
    def __repr__(self):
        return f"<KnowledgeBase(id={self.id}, category='{self.category}', question='{self.question[:50]}...')>"


@contextmanager
def get_session() -> Session:
    """Context manager for database sessions"""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_tables():
    """Create all database tables"""
    Base.metadata.create_all(bind=engine)


def init_database():
    """Initialize database with default data"""
    create_tables()
    
    # Add default business hours if they don't exist
    with get_session() as session:
        existing_hours = session.query(BusinessHours).first()
        if not existing_hours:
            # Default business hours: Monday-Friday 9AM-5PM
            default_hours = [
                BusinessHours(day_of_week=0, open_time=datetime.strptime('09:00', '%H:%M').time(), 
                            close_time=datetime.strptime('17:00', '%H:%M').time()),  # Monday
                BusinessHours(day_of_week=1, open_time=datetime.strptime('09:00', '%H:%M').time(), 
                            close_time=datetime.strptime('17:00', '%H:%M').time()),  # Tuesday
                BusinessHours(day_of_week=2, open_time=datetime.strptime('09:00', '%H:%M').time(), 
                            close_time=datetime.strptime('17:00', '%H:%M').time()),  # Wednesday
                BusinessHours(day_of_week=3, open_time=datetime.strptime('09:00', '%H:%M').time(), 
                            close_time=datetime.strptime('17:00', '%H:%M').time()),  # Thursday
                BusinessHours(day_of_week=4, open_time=datetime.strptime('09:00', '%H:%M').time(), 
                            close_time=datetime.strptime('17:00', '%H:%M').time()),  # Friday
                BusinessHours(day_of_week=5, is_open=False),  # Saturday - Closed
                BusinessHours(day_of_week=6, is_open=False),  # Sunday - Closed
            ]
            
            for hours in default_hours:
                session.add(hours)
            
            session.commit()
            print("✅ Default business hours initialized")
        
        # Add default staff member if none exist
        existing_staff = session.query(StaffStatus).first()
        if not existing_staff:
            default_staff = StaffStatus(staff_member="Reception", is_available=True)
            session.add(default_staff)
            session.commit()
            print("✅ Default staff member initialized")
        
        # Add some default knowledge base entries
        existing_kb = session.query(KnowledgeBase).first()
        if not existing_kb:
            default_kb_entries = [
                KnowledgeBase(
                    category="General",
                    question="What are your business hours?",
                    answer="We are open Monday through Friday from 9:00 AM to 5:00 PM. We are closed on weekends.",
                    keywords="hours, open, closed, time, schedule"
                ),
                KnowledgeBase(
                    category="Contact",
                    question="How can I contact you?",
                    answer="You can reach us by phone during business hours, or leave a message and we'll get back to you.",
                    keywords="contact, phone, message, reach"
                ),
                KnowledgeBase(
                    category="Appointments",
                    question="How do I schedule an appointment?",
                    answer="To schedule an appointment, please call during business hours and our staff will help you find a suitable time.",
                    keywords="appointment, schedule, booking, meeting"
                )
            ]
            
            for entry in default_kb_entries:
                session.add(entry)
            
            session.commit()
            print("✅ Default knowledge base entries initialized")


if __name__ == "__main__":
    print("Initializing Call Assistant database...")
    init_database()
    print("✅ Database initialization complete!")