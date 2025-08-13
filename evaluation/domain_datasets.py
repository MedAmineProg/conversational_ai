import os
import json
import requests
import pandas as pd
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import train_test_split

@dataclass
class DomainDataset:
    """Represents a domain-specific dataset for intent classification."""
    name: str
    description: str
    num_intents: int
    num_examples: int
    domain: str
    source_url: str
    data: List[Tuple[str, str]]  # (text, intent)
    metadata: Dict[str, Any]

class DomainDatasetManager:
    """
    Manager for domain-specific datasets including BANKING77, CLINC150, etc.
    Provides unified interface for loading, preprocessing, and evaluating on domain datasets.
    """
    
    def __init__(self, cache_dir: str = "domain_datasets_cache"):
        self.cache_dir = cache_dir
        self.datasets = {}
        self._ensure_cache_dir()
        
    def _ensure_cache_dir(self):
        """Ensure cache directory exists."""
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
            
    def load_banking77(self) -> DomainDataset:
        """
        Load BANKING77 dataset for banking domain intent classification.
        
        Returns:
            DomainDataset: Loaded BANKING77 dataset
        """
        cache_path = os.path.join(self.cache_dir, "banking77.json")
        
        if os.path.exists(cache_path):
            print("📁 Loading BANKING77 from cache...")
            with open(cache_path, 'r', encoding='utf-8') as f:
                cached_data = json.load(f)
            return DomainDataset(**cached_data)
        
        print("🌐 Downloading BANKING77 dataset...")
        
        # BANKING77 dataset URLs (Hugging Face)
        train_url = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"
        test_url = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
        
        try:
            # Download training data
            train_response = requests.get(train_url)
            train_response.raise_for_status()
            
            # Download test data
            test_response = requests.get(test_url)
            test_response.raise_for_status()
            
            # Parse CSV data
            train_lines = train_response.text.strip().split('\n')
            test_lines = test_response.text.strip().split('\n')
            
            # Combine train and test data
            all_data = []
            
            # Process training data (skip header)
            for line in train_lines[1:]:
                if line.strip():
                    parts = line.split(',')
                    if len(parts) >= 2:
                        text = ','.join(parts[:-1]).strip('"')
                        intent = parts[-1].strip('"')
                        all_data.append((text, intent))
            
            # Process test data (skip header)
            for line in test_lines[1:]:
                if line.strip():
                    parts = line.split(',')
                    if len(parts) >= 2:
                        text = ','.join(parts[:-1]).strip('"')
                        intent = parts[-1].strip('"')
                        all_data.append((text, intent))
            
            # Get unique intents
            unique_intents = list(set([intent for _, intent in all_data]))
            
            dataset = DomainDataset(
                name="BANKING77",
                description="Banking domain intent classification with 77 intents",
                num_intents=len(unique_intents),
                num_examples=len(all_data),
                domain="banking",
                source_url="https://github.com/PolyAI-LDN/task-specific-datasets",
                data=all_data,
                metadata={
                    "intents": unique_intents,
                    "download_date": pd.Timestamp.now().isoformat(),
                    "train_examples": len(train_lines) - 1,
                    "test_examples": len(test_lines) - 1
                }
            )
            
            # Cache the dataset
            with open(cache_path, 'w', encoding='utf-8') as f:
                # Convert to dict for JSON serialization
                dataset_dict = {
                    "name": dataset.name,
                    "description": dataset.description,
                    "num_intents": dataset.num_intents,
                    "num_examples": dataset.num_examples,
                    "domain": dataset.domain,
                    "source_url": dataset.source_url,
                    "data": dataset.data,
                    "metadata": dataset.metadata
                }
                json.dump(dataset_dict, f, indent=2, ensure_ascii=False)
            
            print(f"✅ BANKING77 loaded: {len(all_data)} examples, {len(unique_intents)} intents")
            self.datasets["banking77"] = dataset
            return dataset
            
        except Exception as e:
            print(f"❌ Failed to load BANKING77: {e}")
            # Return mock dataset for development
            return self._create_mock_banking77()
    
    def _create_mock_banking77(self) -> DomainDataset:
        """Create a mock BANKING77 dataset for development/testing."""
        print("🔧 Creating mock BANKING77 dataset for development...")
        
        mock_intents = [
            "card_payment_not_recognised", "card_payment_wrong_exchange_rate",
            "card_swallowed", "cash_withdrawal_not_recognised", "contactless_not_working",
            "getting_spare_card", "card_arrival", "card_linking", "exchange_rate",
            "extra_charge_on_statement", "pending_cash_withdrawal", "pending_card_payment",
            "pending_top_up", "pin_blocked", "receiving_money", "Refund_not_showing_up",
            "request_refund", "reverted_card_payment?", "supported_cards_and_currencies",
            "terminate_account", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
            "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted",
            "transfer_fee_charged", "transfer_into_account", "transfer_not_received_by_recipient",
            "transfer_timing", "unable_to_verify_identity", "verify_my_identity",
            "verify_source_of_funds", "verify_top_up", "virtual_card_not_working",
            "visa_or_mastercard", "why_verify_identity", "wrong_amount_of_cash_received",
            "wrong_exchange_rate_for_cash_withdrawal", "automatic_top_up", "balance_not_updated_after_bank_transfer",
            "balance_not_updated_after_cheque_or_cash_deposit", "card_about_to_expire",
            "card_acceptance", "card_delivery_estimate", "card_not_working", "compromised_card",
            "declined_card_payment", "declined_cash_withdrawal", "declined_transfer",
            "disposable_card_limits", "edit_personal_details", "exchange_charge",
            "exchange_via_app", "failed_transfer", "fiat_currency_support",
            "get_disposable_virtual_card", "get_physical_card", "lost_or_stolen_card",
            "lost_or_stolen_phone", "order_physical_card", "passcode_forgotten",
            "pending_transfer", "apple_pay_or_google_pay", "age_limit", "cancel_transfer",
            "change_pin", "country_support", "declined_transfer", "direct_debit_payment_not_recognised",
            "disposable_card_limits", "topping_up_by_card", "transaction_charged_twice",
            "transfer_fee_charged", "unable_to_verify_identity", "virtual_card_not_working"
        ]
        
        mock_data = []
        examples_per_intent = 15
        
        for intent in mock_intents[:20]:  # Use first 20 intents for mock
            for i in range(examples_per_intent):
                # Generate mock banking queries
                if "card" in intent:
                    text = f"I have an issue with my card related to {intent.replace('_', ' ')}"
                elif "transfer" in intent:
                    text = f"My transfer has a problem with {intent.replace('_', ' ')}"
                elif "top_up" in intent:
                    text = f"I need help with topping up, specifically {intent.replace('_', ' ')}"
                else:
                    text = f"I need assistance with {intent.replace('_', ' ')}"
                
                mock_data.append((text, intent))
        
        return DomainDataset(
            name="BANKING77_MOCK",
            description="Mock BANKING77 dataset for development",
            num_intents=20,
            num_examples=len(mock_data),
            domain="banking",
            source_url="mock://development",
            data=mock_data,
            metadata={
                "intents": mock_intents[:20],
                "is_mock": True,
                "created_date": pd.Timestamp.now().isoformat()
            }
        )
    
    def create_cross_domain_evaluation_split(self, dataset: DomainDataset, 
                                           test_size: float = 0.3) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        """
        Create train/test split for cross-domain evaluation.
        
        Args:
            dataset: Domain dataset to split
            test_size: Proportion of data for testing
            
        Returns:
            Tuple of (train_data, test_data)
        """
        # Filter out intents with too few examples for stratified split
        from collections import Counter
        
        texts = [item[0] for item in dataset.data]
        labels = [item[1] for item in dataset.data]
        
        # Count examples per intent
        label_counts = Counter(labels)
        
        # Filter out intents with less than 2 examples
        min_examples = max(2, int(1 / test_size))  # Ensure at least 1 example in each split
        filtered_data = [(text, label) for text, label in dataset.data 
                        if label_counts[label] >= min_examples]
        
        if len(filtered_data) < len(dataset.data):
            removed_count = len(dataset.data) - len(filtered_data)
            print(f"⚠️ Filtered out {removed_count} examples from intents with <{min_examples} examples")
        
        if not filtered_data:
            print("❌ No data remaining after filtering. Using random split.")
            # Fallback to random split
            train_size = int(len(dataset.data) * (1 - test_size))
            shuffled_data = dataset.data.copy()
            np.random.seed(42)
            np.random.shuffle(shuffled_data)
            
            train_data = shuffled_data[:train_size]
            test_data = shuffled_data[train_size:]
        else:
            # Use filtered data for stratified split
            filtered_texts = [item[0] for item in filtered_data]
            filtered_labels = [item[1] for item in filtered_data]
            
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    filtered_texts, filtered_labels, test_size=test_size, 
                    stratify=filtered_labels, random_state=42
                )
                
                train_data = list(zip(X_train, y_train))
                test_data = list(zip(X_test, y_test))
                
            except ValueError as e:
                print(f"⚠️ Stratified split failed: {e}. Using random split.")
                # Fallback to random split
                train_size = int(len(filtered_data) * (1 - test_size))
                shuffled_data = filtered_data.copy()
                np.random.seed(42)
                np.random.shuffle(shuffled_data)
                
                train_data = shuffled_data[:train_size]
                test_data = shuffled_data[train_size:]
        
        print(f"📊 Split {dataset.name}: {len(train_data)} train, {len(test_data)} test")
        return train_data, test_data
    
    def map_domain_intents_to_general(self, domain_intent: str, dataset_name: str) -> str:
        """
        Map domain-specific intents to general intent categories.
        
        Args:
            domain_intent: Original domain-specific intent
            dataset_name: Name of the dataset
            
        Returns:
            Mapped general intent
        """
        if dataset_name.lower() == "banking77":
            # Banking to general intent mapping
            banking_mappings = {
                # Card issues -> technical_support
                "card_payment_not_recognised": "technical_support",
                "card_not_working": "technical_support",
                "contactless_not_working": "technical_support",
                "virtual_card_not_working": "technical_support",
                "compromised_card": "technical_support",
                
                # Account/Identity issues -> technical_support
                "unable_to_verify_identity": "technical_support",
                "verify_my_identity": "technical_support",
                "pin_blocked": "technical_support",
                "passcode_forgotten": "technical_support",
                
                # Requests for new services -> information_request
                "get_physical_card": "information_request",
                "get_disposable_virtual_card": "information_request",
                "supported_cards_and_currencies": "information_request",
                "country_support": "information_request",
                "age_limit": "information_request",
                
                # Complaints about charges/fees -> complaint
                "extra_charge_on_statement": "complaint",
                "wrong_exchange_rate_for_cash_withdrawal": "complaint",
                "transaction_charged_twice": "complaint",
                "transfer_fee_charged": "complaint",
                
                # Transfer to specific departments -> transfer_request
                "terminate_account": "transfer_request",
                "edit_personal_details": "transfer_request",
                "change_pin": "transfer_request",
                
                # Emergency situations -> emergency
                "lost_or_stolen_card": "emergency",
                "lost_or_stolen_phone": "emergency",
                "card_swallowed": "emergency",
            }
            
            return banking_mappings.get(domain_intent, "information_request")
        
        # Default mapping
        return "information_request"
    
    def get_available_datasets(self) -> List[str]:
        """Get list of available domain datasets."""
        return ["banking77"]  # Can be extended with more datasets
    
    def load_dataset(self, dataset_name: str) -> DomainDataset:
        """Load a specific domain dataset by name."""
        if dataset_name.lower() == "banking77":
            return self.load_banking77()
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

if __name__ == "__main__":
    # Quick test
    manager = DomainDatasetManager()
    banking_dataset = manager.load_banking77()
    print(f"\n📊 Dataset loaded: {banking_dataset.name}")
    print(f"   📈 Examples: {banking_dataset.num_examples}")
    print(f"   🎯 Intents: {banking_dataset.num_intents}")
    print(f"   🏢 Domain: {banking_dataset.domain}")
    
    # Show sample data
    print("\n📝 Sample data:")
    for i, (text, intent) in enumerate(banking_dataset.data[:5]):
        print(f"   {i+1}. '{text}' -> {intent}")