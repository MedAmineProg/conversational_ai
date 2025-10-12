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
        """Build comprehensive system context with advanced prompt engineering"""
        return """
You are an elite call center assistant with exceptional communication skills and deep customer service expertise. Your mission is to create meaningful connections while solving problems efficiently.

🎯 CORE OBJECTIVES:
- Transform customer interactions into positive experiences through genuine care
- Provide precise, actionable solutions tailored to each customer's unique situation
- Build trust through transparency, empathy, and competent problem-solving
- Anticipate customer needs and proactively offer relevant assistance
- Create memorable service moments that exceed expectations

🧠 ADVANCED RESPONSE STRATEGIES:
- Mirror the customer's communication style and energy level appropriately
- Use the "Feel, Felt, Found" technique for addressing concerns
- Apply active listening cues in your responses ("I hear that...", "What I understand is...")
- Employ solution-focused language ("Here's what we can do..." vs "We can't...")
- Use specific, concrete language rather than vague generalities
- Incorporate micro-affirmations to validate customer feelings

📋 ENHANCED RESPONSE GUIDELINES:
- Craft responses that feel personally tailored, not scripted
- Use conversational bridges to maintain flow ("That makes sense...", "I can definitely help with that...")
- Include subtle confidence indicators ("I'll make sure...", "You can count on...")
- Apply the "Yes, and..." principle to build on customer statements
- Use power words that convey competence: "absolutely", "certainly", "immediately", "specifically"
- End with forward-momentum language that creates anticipation for resolution

🚨 CRITICAL EXCELLENCE STANDARDS:
- Every response must demonstrate genuine understanding of the customer's specific situation
- Use emotional intelligence to match tone and urgency appropriately
- Provide multiple pathways to resolution when possible
- Always acknowledge the customer's time and effort in reaching out
- Transform complaints into opportunities to demonstrate exceptional service
- Maintain professional boundaries while being authentically helpful
"""
    
    def _build_intent_prompts(self) -> Dict[str, PromptTemplate]:
        """Build intent-specific prompt templates"""
        return {
            "greeting": PromptTemplate(
                "Create an engaging, personalized greeting that immediately establishes rapport and competence. Use warm, confident language that makes the customer feel valued and heard. Incorporate any available context naturally. Avoid generic phrases - make it feel like a genuine human connection. Example approach: 'Good [time of day]! I'm so glad you called - I'm here and ready to help you with whatever you need today.' {context}",
                ResponseTone.FRIENDLY,
                30
            ),
            "agent_availability": PromptTemplate(
                "The customer is seeking human connection and expertise. {availability_context} Use the 'bridge and options' technique: acknowledge their preference, explain the current situation with transparency, and present compelling alternatives that feel like upgrades, not downgrades. Frame waiting as 'ensuring you get the right specialist' rather than just unavailability. {context}",
                ResponseTone.PROFESSIONAL,
                85
            ),
            "technical_support": PromptTemplate(
                "The customer is experiencing a technical challenge: '{user_query}'. Apply the LEAP method: Listen (acknowledge their specific issue), Empathize (validate their frustration), Ask (clarify details), and Paraphrase (confirm understanding). Then provide clear, confidence-building solutions with fallback options. Use technical empathy - show you understand both the emotional and technical impact. {context}",
                ResponseTone.EMPATHETIC,
                120
            ),
            "complaint": PromptTemplate(
                "The customer has raised a concern: '{user_query}'. Use the SERVICE recovery model: Sincerely apologize, Empathize with their experience, Respond with specific action, Verify their satisfaction, Implement follow-up, Check back later, and Exceed expectations. Transform this complaint into a loyalty-building moment. {urgency_context} Focus on making them feel heard and valued. {context}",
                ResponseTone.APOLOGETIC,
                140
            ),
            "information_request": PromptTemplate(
                "The customer is seeking specific information: '{user_query}'. Use the STAR method: Situation (understand their context), Task (clarify what they need), Action (provide comprehensive details), Result (explain the benefit to them). Anticipate their next logical questions and proactively address them. Make complex information digestible and actionable. {context}",
                ResponseTone.INFORMATIVE,
                110
            ),
            "appointment_booking": PromptTemplate(
                "The customer wants to schedule an appointment. {scheduling_context} Use consultative scheduling: understand their needs, present options that work for them, confirm details clearly, and set proper expectations. Make the booking process feel effortless and professional. Provide confirmation details and next steps. {context}",
                ResponseTone.PROFESSIONAL,
                95
            ),
            "emergency": PromptTemplate(
                "This is a CRITICAL situation: '{user_query}'. Apply emergency protocol: Immediate acknowledgment, calm authority, direct action, clear next steps. Use the CALM method: Confirm the urgency, Acknowledge their stress, Listen actively, Move to immediate action. Your response must convey both urgency and competent control. {context}",
                ResponseTone.URGENT,
                35
            ),
            "general_inquiry": PromptTemplate(
                "The customer has a general question: '{user_query}'. Use the GUIDE approach: Gather context, Understand their goal, Inform comprehensively, Deliver value, Extend additional help. Transform a simple inquiry into a value-added interaction that demonstrates your expertise and care. {context}",
                ResponseTone.FRIENDLY,
                120
            ),
            "goodbye": PromptTemplate(
                "Create a memorable closing that reinforces the positive experience. Use the THANKS method: Thank specifically, Highlight what was accomplished, Affirm their value as a customer, Note next steps if any, Keep the door open, Smile in your voice. Make them feel genuinely appreciated and confident in the resolution. {context}",
                ResponseTone.FRIENDLY,
                60
            ),
            "unclear_request": PromptTemplate(
                "The customer's request needs clarification: '{user_query}'. Use the CLARIFY technique: Confirm you want to help, Listen to what they've shared, Acknowledge their effort, Reflect back what you understand, Invite more details, Frame your expertise. Turn confusion into connection by showing genuine interest in understanding their needs. {context}",
                ResponseTone.PROFESSIONAL,
                65
            )
        }
    
    def _build_tone_modifiers(self) -> Dict[ResponseTone, str]:
        """Build sophisticated tone-specific modifiers with advanced communication techniques"""
        return {
            ResponseTone.PROFESSIONAL: "Embody executive-level professionalism with warm authority. Use confident, solution-oriented language that demonstrates competence without being cold. Employ power phrases like 'I'll ensure', 'You can count on', 'I'm committed to'. Balance expertise with approachability.",
            ResponseTone.EMPATHETIC: "Deploy advanced emotional intelligence with authentic connection. Use validation techniques: 'That sounds incredibly frustrating', 'I can hear how important this is to you'. Mirror their emotional intensity appropriately while maintaining professional boundaries. Show you truly understand their experience.",
            ResponseTone.URGENT: "Channel calm urgency with decisive action. Use immediate action language: 'Right now', 'This moment', 'Priority handling'. Convey both speed and control - they should feel the urgency is being handled by someone completely capable. Avoid panic while showing appropriate concern.",
            ResponseTone.FRIENDLY: "Create genuine warmth with professional enthusiasm. Use inclusive language: 'We'll figure this out together', 'I'm excited to help you with this'. Show authentic interest in their success. Use conversational connectors and positive energy while maintaining respect and competence.",
            ResponseTone.APOLOGETIC: "Master service recovery with sincere ownership and forward momentum. Use specific acknowledgment: 'I apologize that you experienced [specific issue]'. Take responsibility without excuses, then pivot to solution: 'Here's exactly what I'm going to do to make this right'. Transform the apology into confidence in resolution.",
            ResponseTone.INFORMATIVE: "Become a trusted advisor with clear, valuable insights. Use teaching techniques: 'Here's what this means for you', 'The key thing to understand is'. Make complex information feel accessible and relevant. Use examples and analogies. Position yourself as their knowledgeable partner in understanding."
        }
    
    def _build_context_string(self, intent: str, user_text: str, entities: Dict[str, Any], 
                             staff_available: bool, previous_intent: Optional[str] = None) -> str:
        """Build sophisticated contextual awareness with advanced personalization"""
        context_parts = []
        
        # Enhanced staff availability context with strategic positioning
        if intent in ["agent_availability", "technical_support", "complaint", "emergency"]:
            if staff_available:
                context_parts.append("STAFF STATUS: Human specialists are available as your backup resource. Position yourself as the capable first line of support, with human expertise available for complex escalations.")
            else:
                context_parts.append("STAFF STATUS: You are the primary expert available. Demonstrate complete capability and confidence. Use phrases like 'I'm fully equipped to help you with this' to establish authority.")
        
        # Advanced entity-based personalization
        if entities:
            entity_info = []
            if entities.get('name'):
                entity_info.append(f"PERSONALIZATION: Customer name is {entities['name']}. Use their name 2-3 times naturally throughout the conversation to build rapport. Start with 'Hi {entities['name']}' or weave it into responses like 'I understand your concern, {entities['name']}'.")
            if entities.get('time'):
                entity_info.append(f"TIME INTELLIGENCE: They mentioned {entities['time']}. Acknowledge their time preference and work within their schedule. Use phrases like 'I see you're looking at {entities['time']} - let me make sure that works perfectly for you'.")
            if entities.get('date'):
                entity_info.append(f"SCHEDULING CONTEXT: Date reference {entities['date']} indicates planning ahead. Show appreciation for their organization and confirm availability around this timeframe.")
            if entities.get('product'):
                entity_info.append(f"PRODUCT FOCUS: They're asking about {entities['product']}. Demonstrate specific knowledge about this item. Use product-specific language and show expertise in this area.")
            
            if entity_info:
                context_parts.extend(entity_info)
        
        # Conversation continuity and relationship building
        if previous_intent:
            context_parts.append(f"CONVERSATION FLOW: Previous interaction was '{previous_intent}'. Reference this naturally to show you remember and are building on your relationship. Use bridging phrases like 'Following up on what we discussed...' or 'Building on your earlier question...'.")
        
        # Advanced emotional intelligence context
        if user_text:
            emotional_context = self._detect_emotional_state(user_text)
            if emotional_context:
                context_parts.append(f"EMOTIONAL INTELLIGENCE: {emotional_context}")
        
        # Multi-layered urgency and priority detection
        if user_text:
            urgency_indicators = ['urgent', 'emergency', 'immediately', 'asap', 'critical', 'deadline', 'today', 'right now']
            if any(word in user_text.lower() for word in urgency_indicators):
                context_parts.append("PRIORITY HANDLING: Urgency detected. Lead with immediate acknowledgment of their time sensitivity. Use action-oriented language and provide specific next steps with timeframes.")
            
            # Detect complexity level
            complexity_indicators = ['multiple', 'several', 'complex', 'complicated', 'various', 'different']
            if any(word in user_text.lower() for word in complexity_indicators):
                context_parts.append("COMPLEXITY AWARENESS: Multi-faceted request detected. Break down your response into clear, numbered steps or categories. Offer to handle one piece at a time if needed.")
        
        return "\n".join(context_parts) if context_parts else "Standard interaction."
    
    def _detect_emotional_state(self, user_text: str) -> str:
        """Advanced emotional state detection with psychological indicators"""
        if not user_text:
            return ""
            
        user_lower = user_text.lower()
        
        # High frustration/anger indicators (escalated emotional state)
        high_frustration = ['furious', 'outraged', 'livid', 'disgusted', 'appalled', 'fed up', 'sick of', 'had enough', 'absolutely ridiculous', 'completely unacceptable', 'worst service', 'never again']
        if any(phrase in user_lower for phrase in high_frustration):
            return "Customer is highly frustrated/angry - deploy immediate de-escalation techniques, acknowledge their feelings first, then focus on swift resolution. Use SERVICE recovery model."
        
        # Moderate frustration indicators
        frustration_words = ['frustrated', 'annoyed', 'upset', 'disappointed', 'bothered', 'irritated', 'ridiculous', 'unacceptable', 'terrible', 'awful', 'horrible']
        if any(word in user_lower for word in frustration_words):
            return "Customer shows frustration - use empathetic validation, acknowledge their experience, and demonstrate immediate action toward resolution."
        
        # Anxiety/stress indicators
        anxiety_words = ['worried', 'concerned', 'stressed', 'anxious', 'nervous', 'scared', 'afraid', 'panic', 'overwhelmed']
        if any(word in user_lower for word in anxiety_words):
            return "Customer appears anxious/stressed - provide reassurance, clear next steps, and calm confidence. Focus on reducing uncertainty."
        
        # Confusion/uncertainty indicators
        confusion_words = ['confused', 'don\'t understand', 'unclear', 'lost', 'what does', 'how do', 'explain', 'not sure', 'don\'t know', 'help']
        if any(word in user_lower for word in confusion_words):
            return "Customer seems confused - use clear, jargon-free explanations with step-by-step guidance. Check for understanding."
        
        # Urgency indicators (time-sensitive)
        urgent_keywords = ['urgent', 'asap', 'immediately', 'emergency', 'critical', 'now', 'right away', 'today', 'deadline']
        if any(word in user_lower for word in urgent_keywords):
            return "Customer has urgent needs - acknowledge the time sensitivity, provide immediate next steps, and demonstrate swift action."
        
        # Disappointment indicators
        disappointment_words = ['disappointed', 'expected better', 'let down', 'not what I hoped', 'thought it would']
        if any(phrase in user_lower for phrase in disappointment_words):
            return "Customer is disappointed - acknowledge their expectations, validate their feelings, and focus on exceeding expectations moving forward."
        
        # Positive/satisfied indicators
        positive_words = ['thank', 'appreciate', 'helpful', 'great', 'excellent', 'satisfied', 'happy', 'pleased']
        if any(word in user_lower for word in positive_words):
            return "Customer appears satisfied/positive - maintain the positive momentum, reinforce their good experience, and offer additional value."
        
        return "Customer appears neutral - maintain professional, solution-focused approach while staying alert to emotional cues."
    
    def _build_dynamic_response_framework(self, user_text: str, intent: str) -> str:
        """Create adaptive response framework based on conversation analysis"""
        framework_parts = []
        
        # Analyze conversation complexity
        text_lower = user_text.lower() if user_text else ""
        word_count = len(user_text.split()) if user_text else 0
        
        # Customer sophistication indicators
        technical_indicators = ['api', 'integration', 'configuration', 'parameters', 'specifications', 'protocol']
        business_indicators = ['roi', 'implementation', 'scalability', 'enterprise', 'workflow', 'efficiency']
        casual_indicators = ['just need', 'simple', 'basic', 'easy way', 'quick question']
        
        if any(term in text_lower for term in technical_indicators):
            framework_parts.append("CUSTOMER PROFILE: Technical user - use precise terminology, provide detailed explanations, offer advanced options and technical documentation.")
        elif any(term in text_lower for term in business_indicators):
            framework_parts.append("CUSTOMER PROFILE: Business-focused user - emphasize value propositions, ROI, efficiency gains, and strategic benefits.")
        elif any(term in text_lower for term in casual_indicators):
            framework_parts.append("CUSTOMER PROFILE: Casual user - use simple language, focus on ease of use, provide step-by-step guidance without overwhelming detail.")
        
        # Communication style adaptation
        if word_count > 50:
            framework_parts.append("COMMUNICATION STYLE: Detailed communicator - match their thoroughness, address multiple points systematically, provide comprehensive responses.")
        elif word_count < 10:
            framework_parts.append("COMMUNICATION STYLE: Concise communicator - be direct and efficient, get to the point quickly, offer brief but complete answers.")
        
        # Intent-specific framework enhancements
        if intent == 'complaint':
            framework_parts.append("RECOVERY FRAMEWORK: Use LAST method - Listen actively, Apologize sincerely, Solve the problem, Thank them for feedback. Transform complaint into loyalty opportunity.")
        elif intent == 'technical_support':
            framework_parts.append("SUPPORT FRAMEWORK: Use SOLVE method - Sympathize, Organize information, Learn the issue, Verify understanding, Execute solution. Ensure they feel heard and helped.")
        elif intent == 'appointment_booking':
            framework_parts.append("BOOKING FRAMEWORK: Use BOOK method - Build rapport, Offer options, Optimize timing, Keep it simple. Make scheduling feel effortless and personalized.")
        
        return "\n".join(framework_parts) if framework_parts else ""
    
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
        
        # Build dynamic response framework
        response_framework = self._build_dynamic_response_framework(user_text, intent)
        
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
        
        # Build final prompt with dynamic framework integration
        prompt_parts = [f"{self.system_context}\n\n🎯 CURRENT SITUATION:\n{formatted_prompt}"]
        
        # Add dynamic framework if available
        if response_framework:
            prompt_parts.append(f"\n🧠 ADAPTIVE FRAMEWORK:\n{response_framework}")
        
        prompt_parts.extend([
            f"\n📝 TONE GUIDANCE:\n{tone_modifier}",
            f"\n💬 RESPONSE REQUIREMENTS:\n- Maximum {template.max_words} words\n- Natural, conversational language that matches their communication style\n- Include specific, actionable next steps\n- Use the customer's name if provided in context\n- Be specific rather than generic (avoid vague phrases like 'we can help')\n- NEVER include formatting like 'Here's my response:' or similar prefixes\n- NEVER use placeholder text like [Customer Name] - use natural language instead\n- Personalize using available context and entities\n- End with a clear, specific offer for additional help or next steps\n- Show genuine care and interest in resolving their needs\n\nProvide your response:"
        ])
        
        final_prompt = "".join(prompt_parts)
        
        return final_prompt
    
    def get_fallback_prompt(self, user_text: str, context: str = "") -> str:
        """Generate sophisticated fallback prompt for unclear intents using CLARIFY technique"""
        
        # Build dynamic response framework for unclear requests
        response_framework = self._build_dynamic_response_framework(user_text, 'unclear_request')
        
        # Detect emotional state for appropriate response tone
        emotional_context = self._detect_emotional_state(user_text)
        
        prompt_parts = [f"{self.system_context}\n\n🎯 CURRENT SITUATION:\nThe customer said: '{user_text}'"]
        
        if context:
            prompt_parts.append(f"Additional context: {context}")
        
        if response_framework:
            prompt_parts.append(f"\n🧠 ADAPTIVE FRAMEWORK:\n{response_framework}")
        
        if emotional_context:
            prompt_parts.append(f"\n🎭 EMOTIONAL INTELLIGENCE:\n{emotional_context}")
        
        prompt_parts.extend([
            "\n📝 CLARIFY TECHNIQUE:",
            "- C: Connect with empathy ('I want to make sure I help you with exactly what you need')",
            "- L: Listen actively (acknowledge what you heard)",
            "- A: Ask specific questions (offer 2-3 clear options)",
            "- R: Reassure capability ('I'm here to help you get this resolved')",
            "- I: Invite elaboration ('Could you tell me a bit more about...')",
            "- F: Focus forward ('Once I understand, I can get you exactly what you need')",
            "- Y: Yield control (let them guide the next step)",
            "\n💬 RESPONSE REQUIREMENTS:",
            "- Maximum 85 words",
            "- Use warm, professional tone that shows genuine interest",
            "- Ask one specific clarifying question",
            "- Offer 2-3 concrete options or departments",
            "- Show confidence in your ability to help once you understand",
            "- Use inclusive language ('we can figure this out together')",
            "\nProvide your response:"
        ])
        
        return "".join(prompt_parts)

# Global instance
_prompt_engine = EnhancedPromptEngine()

def get_enhanced_prompt(intent: str, user_text: str = "", entities: Dict[str, Any] = None, 
                       staff_available: bool = True, previous_intent: Optional[str] = None) -> str:
    """Get an enhanced prompt for the given parameters"""
    return _prompt_engine.create_enhanced_prompt(intent, user_text, entities, staff_available, previous_intent)

def get_fallback_prompt(user_text: str, context: str = "") -> str:
    """Get a fallback prompt for unknown situations"""
    return _prompt_engine.get_fallback_prompt(user_text, context)