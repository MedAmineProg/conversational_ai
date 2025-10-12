from server.database.db_setup import StaffStatus, CallLog, BusinessHours, get_session
from sqlalchemy.orm import Session
from sqlalchemy import func, update, delete
from datetime import datetime, time
from typing import Optional, List, Dict, Any # Added Optional here, and List, Dict, Any for good measure if used elsewhere

# Staff Status Operations
def get_staff_availability() -> bool:
    """Check if any staff member is available."""
    with get_session() as session:
        available_staff = session.query(StaffStatus).filter_by(is_available=True).first()
        return bool(available_staff)

def update_staff_status(staff_member: str, is_available: bool) -> None:
    """Update the availability status of a staff member."""
    with get_session() as session:
        staff = session.query(StaffStatus).filter_by(staff_member=staff_member).first()
        if staff:
            staff.is_available = is_available
            staff.last_updated = datetime.utcnow()
            session.commit()

# Call Logging Operations
def log_call(client_intent: str, staff_available: bool, response_given: str,
            audio_file_path: Optional[str] = None) -> None:
    """Log a call interaction in the database."""
    with get_session() as session:
        log = CallLog(
            client_intent=client_intent,
            staff_available=staff_available,
            response_given=response_given,
            audio_file_path=audio_file_path
        )
        session.add(log)
        session.commit()

def get_recent_calls(limit: int = 10) -> List[CallLog]:
    """Get the most recent call logs."""
    with get_session() as session:
        return session.query(CallLog).order_by(CallLog.timestamp.desc()).limit(limit).all()

# Business Hours Operations
def is_currently_open() -> bool:
    """Check if the business is currently open based on business hours."""
    current_time = datetime.now()
    current_day = current_time.weekday()  # 0-6 for Monday-Sunday
    current_time_str = current_time.strftime("%H:%M")
    
    with get_session() as session:
        hours = session.query(BusinessHours).filter_by(day_of_week=current_day).first()
        if not hours or hours.is_closed:
            return False
        
        return hours.open_time <= current_time_str <= hours.close_time

def get_business_hours() -> List[BusinessHours]:
    """Get all business hours."""
    with get_session() as session:
        return session.query(BusinessHours).order_by(BusinessHours.day_of_week).all()

def update_business_hours(day: int, open_time: str, close_time: str, is_closed: bool = False) -> None:
    """Update business hours for a specific day."""
    with get_session() as session:
        hours = session.query(BusinessHours).filter_by(day_of_week=day).first()
        if hours:
            hours.open_time = open_time
            hours.close_time = close_time
            hours.is_closed = is_closed
            session.commit()
 
# REMOVE THE DUPLICATE log_call DEFINITION THAT WAS HERE:
# def log_call(
#     db: Session,
#     user_query: str,
#     intent: str,
#     entities: Optional[dict] = None, 
#     response_text: str = "",
#     staff_available: Optional[bool] = None,
#     audio_file_path: Optional[str] = None
# ) -> None:
#     """Log a call interaction in the database."""
#     with get_session() as session:
#         log = CallLog(
#             client_intent=client_intent, # This line would also be an error as client_intent is not defined in this scope
#             staff_available=staff_available,
#             response_given=response_given,
#             audio_file_path=audio_file_path
#         )
#         session.add(log)
#         session.commit()

def get_recent_calls(limit: int = 10) -> List[CallLog]:
    """Get the most recent call logs."""
    with get_session() as session:
        return session.query(CallLog).order_by(CallLog.timestamp.desc()).limit(limit).all()

# Business Hours Operations
def is_currently_open() -> bool:
    """Check if the business is currently open based on business hours."""
    current_time = datetime.now()
    current_day = current_time.weekday()  # 0-6 for Monday-Sunday
    current_time_str = current_time.strftime("%H:%M")
    
    with get_session() as session:
        hours = session.query(BusinessHours).filter_by(day_of_week=current_day).first()
        if not hours or hours.is_closed:
            return False
        
        return hours.open_time <= current_time_str <= hours.close_time

def get_business_hours() -> List[BusinessHours]:
    """Get all business hours."""
    with get_session() as session:
        return session.query(BusinessHours).order_by(BusinessHours.day_of_week).all()

def update_business_hours(day: int, open_time: str, close_time: str, is_closed: bool = False) -> None:
    """Update business hours for a specific day."""
    with get_session() as session:
        hours = session.query(BusinessHours).filter_by(day_of_week=day).first()
        if hours:
            hours.open_time = open_time
            hours.close_time = close_time
            hours.is_closed = is_closed
            session.commit()