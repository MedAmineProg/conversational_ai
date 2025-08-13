# Intent Mapping Module for Cross-Domain Evaluation
# Maps domain-specific intents to general intent categories

import re
from typing import Dict, List, Tuple
from dataclasses import dataclass

@dataclass
class IntentMapping:
    """Represents a mapping between domain-specific and general intents."""
    domain_intent: str
    general_intent: str
    confidence: float
    reasoning: str

class IntentMapper:
    """Maps domain-specific intents to general categories using semantic rules."""
    
    def __init__(self):
        self.banking_to_general_map = self._create_banking_mapping()
        self.general_intents = {
            'greeting', 'agent_availability', 'appointment_booking', 
            'message_taking', 'information_request', 'complaint', 
            'transfer_request', 'goodbye', 'emergency', 'technical_support'
        }
    
    def _create_banking_mapping(self) -> Dict[str, IntentMapping]:
        """Create comprehensive mapping from BANKING77 intents to general categories."""
        mappings = {}
        
        # Emergency situations
        emergency_intents = [
            'lost_or_stolen_card', 'lost_or_stolen_phone', 'compromised_card',
            'card_swallowed', 'pin_blocked', 'freeze_account'
        ]
        for intent in emergency_intents:
            mappings[intent] = IntentMapping(
                domain_intent=intent,
                general_intent='emergency',
                confidence=0.95,
                reasoning='Security/safety critical situation requiring immediate attention'
            )
        
        # Technical support issues
        technical_intents = [
            'card_not_working', 'contactless_not_working', 'card_payment_not_recognised',
            'card_payment_wrong_exchange_rate', 'card_arrival', 'card_linking',
            'apple_pay_or_google_pay', 'virtual_card_not_working', 'atm_support',
            'automatic_top_up', 'beneficiary_not_allowed', 'cancel_transfer',
            'card_acceptance', 'card_delivery_estimate', 'change_pin', 'declined_card_payment',
            'declined_cash_withdrawal', 'declined_transfer', 'direct_debit_payment_not_recognised',
            'disposable_card_limits', 'edit_personal_details', 'exchange_charge',
            'exchange_rate', 'exchange_via_app', 'extra_charge_on_statement',
            'failed_transfer', 'fiat_currency_support', 'get_disposable_virtual_card',
            'get_physical_card', 'passcode_forgotten', 'pending_card_payment',
            'pending_cash_withdrawal', 'pending_top_up', 'pending_transfer',
            'receiving_money', 'request_refund', 'reverted_card_payment',
            'supported_cards_and_currencies', 'terminate_account', 'topping_up_by_card',
            'transaction_charged_twice', 'transfer_fee_charged', 'transfer_into_account',
            'transfer_not_received_by_recipient', 'transfer_timing', 'unable_to_verify_identity',
            'verify_my_identity', 'verify_source_of_funds', 'verify_top_up',
            'why_verify_identity', 'wrong_amount_of_cash_received', 'wrong_exchange_rate_for_cash_withdrawal'
        ]
        for intent in technical_intents:
            mappings[intent] = IntentMapping(
                domain_intent=intent,
                general_intent='technical_support',
                confidence=0.85,
                reasoning='Technical issue requiring support or troubleshooting'
            )
        
        # Information requests
        info_intents = [
            'balance_not_updated_after_bank_transfer', 'balance_not_updated_after_cheque_or_cash_deposit',
            'cash_withdrawal_charge', 'cash_withdrawal_not_recognised', 'country_support',
            'getting_spare_card', 'getting_virtual_card', 'order_physical_card',
            'top_up_by_bank_transfer_charge', 'top_up_by_card_charge', 'top_up_by_cash_or_cheque',
            'top_up_failed', 'top_up_limits', 'top_up_reverted', 'transaction_charged_twice',
            'Refund_not_showing_up', 'age_limit', 'card_about_to_expire', 'card_delivery_estimate',
            'supported_cards_and_currencies', 'top_up_by_bank_transfer_charge'
        ]
        for intent in info_intents:
            mappings[intent] = IntentMapping(
                domain_intent=intent,
                general_intent='information_request',
                confidence=0.80,
                reasoning='Request for information or account status'
            )
        
        # Complaints
        complaint_intents = [
            'extra_charge_on_statement', 'wrong_exchange_rate_for_cash_withdrawal',
            'transaction_charged_twice', 'transfer_fee_charged', 'cash_withdrawal_charge',
            'top_up_by_bank_transfer_charge', 'top_up_by_card_charge', 'exchange_charge'
        ]
        for intent in complaint_intents:
            mappings[intent] = IntentMapping(
                domain_intent=intent,
                general_intent='complaint',
                confidence=0.75,
                reasoning='Expression of dissatisfaction with service or charges'
            )
        
        return mappings
    
    def map_banking_intent(self, banking_intent: str) -> str:
        """Map a BANKING77 intent to a general intent category."""
        if banking_intent in self.banking_to_general_map:
            return self.banking_to_general_map[banking_intent].general_intent
        
        # Fallback: semantic analysis
        return self._semantic_fallback_mapping(banking_intent)
    
    def _semantic_fallback_mapping(self, intent: str) -> str:
        """Fallback mapping using semantic keywords."""
        intent_lower = intent.lower()
        
        # Emergency keywords
        if any(keyword in intent_lower for keyword in ['lost', 'stolen', 'compromised', 'blocked', 'freeze']):
            return 'emergency'
        
        # Technical support keywords
        if any(keyword in intent_lower for keyword in ['not_working', 'failed', 'declined', 'error', 'support']):
            return 'technical_support'
        
        # Complaint keywords
        if any(keyword in intent_lower for keyword in ['charge', 'wrong', 'extra', 'fee']):
            return 'complaint'
        
        # Information request keywords
        if any(keyword in intent_lower for keyword in ['balance', 'status', 'limit', 'rate', 'delivery']):
            return 'information_request'
        
        # Default fallback
        return 'information_request'
    
    def get_mapping_confidence(self, banking_intent: str) -> float:
        """Get confidence score for intent mapping."""
        if banking_intent in self.banking_to_general_map:
            return self.banking_to_general_map[banking_intent].confidence
        return 0.5  # Low confidence for fallback mappings
    
    def get_mapping_reasoning(self, banking_intent: str) -> str:
        """Get reasoning for intent mapping."""
        if banking_intent in self.banking_to_general_map:
            return self.banking_to_general_map[banking_intent].reasoning
        return 'Fallback semantic mapping based on keywords'
    
    def analyze_mapping_coverage(self, banking_intents: List[str]) -> Dict[str, any]:
        """Analyze mapping coverage and quality for a list of intents."""
        total_intents = len(banking_intents)
        mapped_intents = sum(1 for intent in banking_intents if intent in self.banking_to_general_map)
        fallback_intents = total_intents - mapped_intents
        
        # Count mappings by general category
        category_counts = {}
        confidence_scores = []
        
        for intent in banking_intents:
            general_intent = self.map_banking_intent(intent)
            category_counts[general_intent] = category_counts.get(general_intent, 0) + 1
            confidence_scores.append(self.get_mapping_confidence(intent))
        
        return {
            'total_intents': total_intents,
            'explicit_mappings': mapped_intents,
            'fallback_mappings': fallback_intents,
            'mapping_coverage': mapped_intents / total_intents,
            'average_confidence': sum(confidence_scores) / len(confidence_scores),
            'category_distribution': category_counts,
            'unmapped_intents': [intent for intent in banking_intents 
                               if intent not in self.banking_to_general_map]
        }
    
    def create_mapped_dataset(self, banking_dataset: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """Convert banking dataset to general intent format."""
        mapped_dataset = []
        
        for text, banking_intent in banking_dataset:
            general_intent = self.map_banking_intent(banking_intent)
            mapped_dataset.append((text, general_intent))
        
        return mapped_dataset
    
    def get_mapping_statistics(self, banking_intents: List[str]) -> str:
        """Generate human-readable mapping statistics."""
        analysis = self.analyze_mapping_coverage(banking_intents)
        
        stats = f"""
🎯 Intent Mapping Analysis
========================

📊 Coverage Statistics:
  • Total Banking Intents: {analysis['total_intents']}
  • Explicit Mappings: {analysis['explicit_mappings']} ({analysis['mapping_coverage']:.1%})
  • Fallback Mappings: {analysis['fallback_mappings']}
  • Average Confidence: {analysis['average_confidence']:.2f}

🏷️ General Category Distribution:
"""
        
        for category, count in sorted(analysis['category_distribution'].items()):
            percentage = count / analysis['total_intents'] * 100
            stats += f"  • {category}: {count} ({percentage:.1f}%)\n"
        
        if analysis['unmapped_intents']:
            stats += f"\n⚠️ Unmapped Intents ({len(analysis['unmapped_intents'])}):\n"
            for intent in analysis['unmapped_intents'][:10]:  # Show first 10
                stats += f"  • {intent}\n"
            if len(analysis['unmapped_intents']) > 10:
                stats += f"  • ... and {len(analysis['unmapped_intents']) - 10} more\n"
        
        return stats

# Example usage and testing
if __name__ == "__main__":
    mapper = IntentMapper()
    
    # Test some banking intents
    test_intents = [
        'lost_or_stolen_card',
        'card_not_working', 
        'balance_not_updated_after_bank_transfer',
        'extra_charge_on_statement',
        'get_physical_card'
    ]
    
    print("🧪 Testing Intent Mapping:")
    print("=" * 30)
    
    for intent in test_intents:
        general = mapper.map_banking_intent(intent)
        confidence = mapper.get_mapping_confidence(intent)
        reasoning = mapper.get_mapping_reasoning(intent)
        
        print(f"\n🏦 Banking: {intent}")
        print(f"🎯 General: {general}")
        print(f"📊 Confidence: {confidence:.2f}")
        print(f"💭 Reasoning: {reasoning}")
    
    # Test coverage analysis
    print("\n" + mapper.get_mapping_statistics(test_intents))