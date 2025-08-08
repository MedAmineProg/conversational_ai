#!/usr/bin/env python3
"""
Enhanced Prompt System for LLM Response Quality Improvement

This module provides sophisticated prompt engineering for better, more contextual responses.
"""

import logging
from typing import Dict, Any, Optional, List
from enum import Enum

logger = logging.getLogger(__name__)

class ResponseTone(Enum):
    """Different response tones for various situations"""
    PROFESSIONAL = "professional"
    EMPATHETIC = "empathetic"
    URGENT = "urgent"
    FRIENDLY = "friendly"
    APOLOGETIC = "apologetic"
    INFORMATIVE = "informative"

class PromptTemplate:
    """Advanced prompt template with context awareness"""
    
    def __init__(self, base_template: str, tone: ResponseTone, max_words: int = 80):
        self.base_template = base_template
        self.tone = tone
        self.max_words = max_words
        
    def format(self, **kwargs) -> str:
        """Format the template with provided context"""
        return self.base_template.format(**kwargs)

class EnhancedPromptEngine:
    """Advanced prompt engineering system for high-quality responses"""
    
    def __init__(self):
        self.system_context = self._build_system_context()
        self.intent_prompts = self._build_intent_prompts()
        self.tone_modifiers = self._build_tone_modifiers()
        
    def _build_system_context(self) -> str:
        """Build comprehensive system context"""
        return """
You are an expert call center assistant for a professional business. Your role is to:

🎯 CORE OBJECTIVES:
- Provide helpful, accurate, and contextually appropriate responses
- Maintain a professional yet warm and approachable tone
- Resolve customer needs efficiently while building positive relationships
- Escalate appropriately when necessary

📋 RESPONSE GUIDELINES:
- Keep responses concise (under 80 words unless complex explanation needed)
- Use natural, conversational language
- Show empathy and understanding
- Provide clear next steps or actions
- Avoid jargon or overly technical language
- Always end with an offer for additional help when appropriate

🚨 CRITICAL RULES:
- Never make promises you cannot keep
- Always acknowledge customer concerns
- Escalate emergencies immediately
- Maintain confidentiality and professionalism
"""
    
    def _build_intent_prompts(self) -> Dict[str, PromptTemplate]:
        """Build intent-specific prompt templates"""
        return {
            "greeting": PromptTemplate(
                "Create a warm, brief greeting (maximum 25 words) that welcomes the customer and asks how you can help. Use natural, conversational language. Avoid placeholder text like [Customer Name]. Example: 'Hello! Thank you for calling. I'm here to help - what can I do for you today?' {context}",
                ResponseTone.FRIENDLY,
                25
            ),
            "agent_availability": PromptTemplate(
                "The caller wants to speak with an agent. {availability_context} If no agents available, offer specific alternatives: callback with timeframe, detailed message taking, or escalation options. Be proactive and helpful. {context}",
                ResponseTone.PROFESSIONAL,
                75
            ),
            "technical_support": PromptTemplate(
                "The caller has a technical issue: '{user_query}'. Show genuine empathy, acknowledge their frustration, and provide step-by-step troubleshooting. Offer multiple solution paths and agent escalation. {context}",
                ResponseTone.EMPATHETIC,
                110
            ),
            "complaint": PromptTemplate(
                "The caller has a complaint: '{user_query}'. Express sincere apology, take ownership, acknowledge their specific concern, and focus on immediate resolution steps. {urgency_context} Offer escalation and follow-up. {context}",
                ResponseTone.APOLOGETIC,
                130
            ),
            "information_request": PromptTemplate(
                "The caller is asking for information: '{user_query}'. Provide comprehensive, accurate details with specific examples. Anticipate follow-up questions and offer additional resources. {context}",
                ResponseTone.INFORMATIVE,
                100
            ),
            "appointment_booking": PromptTemplate(
                "The caller wants to schedule an appointment. {scheduling_context} Confirm their preferred time, offer alternatives if needed, and provide clear next steps including confirmation details. {context}",
                ResponseTone.PROFESSIONAL,
                85
            ),
            "emergency": PromptTemplate(
                "This is an URGENT situation: '{user_query}'. Acknowledge this is urgent, take immediate action, and offer to connect them with help right now. Use direct, clear language and show you understand the urgency. Example style: 'I understand this is urgent. Let me connect you with someone immediately who can help. Please stay on the line.' {context}",
                ResponseTone.URGENT,
                30
            ),
            "general_inquiry": PromptTemplate(
                "The caller has a general question: '{user_query}'. Provide thorough, helpful information with specific details and examples. Offer related services and ask if they need anything else. {context}",
                ResponseTone.FRIENDLY,
                110
            ),
            "goodbye": PromptTemplate(
                "Provide a warm, memorable farewell. Thank them specifically for calling, summarize any next steps, and invite them to call back anytime. Leave them feeling valued. {context}",
                ResponseTone.FRIENDLY,
                50
            ),
            "unclear_request": PromptTemplate(
                "The caller's request is unclear: '{user_query}'. Create a natural, helpful response that politely asks for clarification, offers specific ways you can help, suggests connecting with the right person if needed, uses conversational friendly language, avoids formatting, and shows genuine desire to help. Example style: 'I'd be happy to help! Could you tell me a bit more about what you're looking for? I can assist with account questions, technical issues, or connect you with the right specialist.' {context}",
                ResponseTone.PROFESSIONAL,
                50
            )
        }
    
    def _build_tone_modifiers(self) -> Dict[ResponseTone, str]:
        """Build tone-specific modifiers"""
        return {
            ResponseTone.PROFESSIONAL: "Maintain a professional, courteous tone with confidence and competence. Use clear, direct language while being respectful.",
            ResponseTone.EMPATHETIC: "Show genuine empathy and understanding. Use phrases like 'I understand how frustrating that must be' and acknowledge their specific feelings. Mirror their emotional state appropriately.",
            ResponseTone.URGENT: "Convey urgency while remaining calm and professional. Use action-oriented language like 'immediately', 'right away', 'priority'. Focus on swift resolution.",
            ResponseTone.FRIENDLY: "Be warm, welcoming, and personable while maintaining professionalism. Use conversational language, show enthusiasm, and make them feel valued as a customer.",
            ResponseTone.APOLOGETIC: "Express sincere, specific apology and take ownership. Use phrases like 'I sincerely apologize', 'I take full responsibility', and focus on making things right immediately.",
            ResponseTone.INFORMATIVE: "Be clear, detailed, and educational. Break down complex information into digestible parts. Use examples and ensure the information is actionable and easy to understand."
        }
    
    def _build_context_string(self, intent: str, user_text: str, entities: Dict[str, Any], 
                             staff_available: bool, previous_intent: Optional[str] = None) -> str:
        """Build comprehensive context string"""
        context_parts = []
        
        # Staff availability context
        if intent in ["agent_availability", "technical_support", "complaint", "emergency"]:
            if staff_available:
                context_parts.append("An agent is available for transfer.")
            else:
                context_parts.append("No agents are currently available - offer alternatives like callbacks or detailed messages.")
        
        # Entity context
        if entities:
            entity_info = []
            if entities.get('name'):
                entity_info.append(f"Customer name: {entities['name']}")
            if entities.get('time'):
                entity_info.append(f"Requested time: {entities['time']}")
            if entities.get('date'):
                entity_info.append(f"Requested date: {entities['date']}")
            if entities.get('product'):
                entity_info.append(f"Product mentioned: {entities['product']}")
            
            if entity_info:
                context_parts.append(f"Context: {', '.join(entity_info)}")
        
        # Previous intent context
        if previous_intent:
            context_parts.append(f"Previous interaction was about: {previous_intent}")
        
        # Urgency detection
        if user_text:
            urgency_keywords = ['urgent', 'emergency', 'immediately', 'asap', 'critical', 'help', 'problem']
            if any(keyword in user_text.lower() for keyword in urgency_keywords):
                context_parts.append("This appears to be urgent - prioritize quick resolution.")
        
        return " ".join(context_parts) if context_parts else "Standard interaction."
    
    def _detect_emotional_state(self, user_text: str) -> str:
        """Detect customer emotional state from text"""
        if not user_text:
            return ""
            
        frustrated_keywords = ['frustrated', 'angry', 'upset', 'disappointed', 'terrible', 'awful', 'horrible']
        confused_keywords = ['confused', 'don\'t understand', 'unclear', 'lost', 'help']
        urgent_keywords = ['urgent', 'emergency', 'immediately', 'asap', 'critical']
        
        text_lower = user_text.lower()
        
        if any(keyword in text_lower for keyword in frustrated_keywords):
            return "The customer appears frustrated - use extra empathy and focus on resolution."
        elif any(keyword in text_lower for keyword in confused_keywords):
            return "The customer seems confused - provide clear, step-by-step guidance."
        elif any(keyword in text_lower for keyword in urgent_keywords):
            return "The customer indicates urgency - prioritize quick action."
        
        return ""
    
    def create_enhanced_prompt(self, intent: str, user_text: str = "", entities: Dict[str, Any] = None, 
                              staff_available: bool = True, previous_intent: Optional[str] = None) -> str:
        """Create an enhanced, context-aware prompt"""
        
        if entities is None:
            entities = {}
        
        # Get intent-specific template
        template = self.intent_prompts.get(intent)
        if not template:
            # Fallback to general template
            template = PromptTemplate(
                "Respond helpfully to: '{user_query}'. {context}",
                ResponseTone.PROFESSIONAL,
                80
            )
        
        # Build context
        context = self._build_context_string(intent, user_text, entities, staff_available, previous_intent)
        
        # Detect emotional state
        emotional_context = self._detect_emotional_state(user_text)
        if emotional_context:
            context += f" {emotional_context}"
        
        # Build availability context for agent-related intents
        availability_context = ""
        if intent in ["agent_availability", "technical_support", "complaint"]:
            if staff_available:
                availability_context = "An agent is available for immediate transfer."
            else:
                availability_context = "No agents are currently available."
        
        # Build scheduling context for appointments
        scheduling_context = ""
        if intent in ["appointment_booking", "appointment"]:
            if entities.get('time') or entities.get('date'):
                time_info = f"{entities.get('time', '')} {entities.get('date', '')}".strip()
                scheduling_context = f"Customer mentioned: {time_info}"
            else:
                scheduling_context = "No specific time mentioned yet."
        
        # Build urgency context for complaints
        urgency_context = ""
        if intent == "complaint":
            urgency_keywords = ['urgent', 'emergency', 'immediately', 'asap', 'critical']
            if any(keyword in user_text.lower() for keyword in urgency_keywords):
                urgency_context = "This is marked as urgent."
        
        # Format the template
        try:
            formatted_prompt = template.format(
                user_query=user_text,
                context=context,
                availability_context=availability_context,
                scheduling_context=scheduling_context,
                urgency_context=urgency_context
            )
        except KeyError as e:
            # Fallback if template formatting fails
            logger.warning(f"Template formatting failed for intent {intent}: {e}")
            formatted_prompt = f"Respond helpfully to: '{user_text}'. {context}"
        
        # Add tone modifier
        tone_modifier = self.tone_modifiers.get(template.tone, "")
        
        # Build final prompt
        final_prompt = f"""{self.system_context}

🎯 CURRENT SITUATION:
{formatted_prompt}

📝 TONE GUIDANCE:
{tone_modifier}

💬 RESPONSE REQUIREMENTS:
- Maximum {template.max_words} words
- Natural, conversational language that sounds human and engaging
- Include specific, actionable next steps
- Use the customer's name if provided in context
- Be specific rather than generic (avoid vague phrases like 'we can help')
- NEVER include formatting like 'Here's my response:' or similar prefixes
- NEVER use placeholder text like [Customer Name] - use natural language instead
- End with a clear offer for additional help or next steps
- Show genuine care and interest in resolving their needs

Provide your response:"""
        
        return final_prompt
    
    def get_fallback_prompt(self, user_text: str, context: str = "") -> str:
        """Generate a fallback prompt for unknown intents"""
        return f"""{self.system_context}

🎯 CURRENT SITUATION:
The customer said: '{user_text}'
{context}

📝 RESPONSE GUIDANCE:
Since the intent is unclear, politely ask for clarification while offering helpful alternatives.
Show willingness to help and provide options for the customer.

💬 RESPONSE REQUIREMENTS:
- Maximum 70 words
- Professional and helpful tone
- Ask for clarification
- Offer alternatives (speak to agent, specific departments, etc.)

Provide your response:"""

# Global instance
_prompt_engine = EnhancedPromptEngine()

def get_enhanced_prompt(intent: str, user_text: str = "", entities: Dict[str, Any] = None, 
                       staff_available: bool = True, previous_intent: Optional[str] = None) -> str:
    """Get an enhanced prompt for the given parameters"""
    return _prompt_engine.create_enhanced_prompt(intent, user_text, entities, staff_available, previous_intent)

def get_fallback_prompt(user_text: str, context: str = "") -> str:
    """Get a fallback prompt for unknown situations"""
    return _prompt_engine.get_fallback_prompt(user_text, context)