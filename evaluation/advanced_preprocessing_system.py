import numpy as np
import pandas as pd
import re
import string
import unicodedata
from typing import List, Dict, Tuple, Optional, Any, Union, Callable
import json
import pickle
from datetime import datetime
import logging
from dataclasses import dataclass, field
from collections import defaultdict, Counter
import warnings
from abc import ABC, abstractmethod

# NLP libraries
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer, SnowballStemmer
from nltk.tag import pos_tag
from nltk.chunk import ne_chunk
from nltk.sentiment import SentimentIntensityAnalyzer

# Sklearn preprocessing
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, HashingVectorizer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA, TruncatedSVD, LatentDirichletAllocation
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin

# Advanced NLP
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logging.warning("spaCy not available. Some advanced features will be disabled.")

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    logging.warning("TextBlob not available. Some sentiment features will be disabled.")

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('maxent_ne_chunker', quiet=True)
    nltk.download('words', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
except Exception as e:
    logger.warning(f"Error downloading NLTK data: {str(e)}")

@dataclass
class PreprocessingConfig:
    """Configuration for advanced preprocessing"""
    # Text cleaning
    lowercase: bool = True
    remove_punctuation: bool = True
    remove_numbers: bool = False
    remove_special_chars: bool = True
    normalize_unicode: bool = True
    remove_extra_whitespace: bool = True
    
    # Tokenization
    tokenization_method: str = "nltk"  # "nltk", "spacy", "simple"
    
    # Stop words
    remove_stopwords: bool = True
    custom_stopwords: List[str] = field(default_factory=list)
    stopwords_language: str = "english"
    
    # Stemming/Lemmatization
    use_stemming: bool = False
    use_lemmatization: bool = True
    stemmer_type: str = "porter"  # "porter", "snowball"
    lemmatizer_type: str = "wordnet"  # "wordnet", "spacy"
    
    # N-grams
    use_ngrams: bool = True
    ngram_range: Tuple[int, int] = (1, 3)
    
    # Feature extraction
    vectorization_method: str = "tfidf"  # "tfidf", "count", "hashing", "word2vec", "hybrid"
    max_features: int = 10000
    min_df: int = 2
    max_df: float = 0.95
    
    # Advanced features
    extract_pos_tags: bool = True
    extract_named_entities: bool = True
    extract_sentiment: bool = True
    extract_readability: bool = True
    extract_linguistic_features: bool = True
    
    # Dimensionality reduction
    use_dimensionality_reduction: bool = True
    reduction_method: str = "svd"  # "pca", "svd", "lda"
    n_components: int = 300
    
    # Feature selection
    use_feature_selection: bool = True
    selection_method: str = "chi2"  # "chi2", "mutual_info", "variance"
    k_best_features: int = 5000
    
    # Scaling
    use_scaling: bool = True
    scaling_method: str = "standard"  # "standard", "minmax", "robust"
    
    # Caching
    cache_preprocessed: bool = True
    cache_features: bool = True

class TextCleaner:
    """Advanced text cleaning utilities"""
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        
        # Compile regex patterns for efficiency
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.phone_pattern = re.compile(r'\b(?:\+?1[-.]?)?\(?([0-9]{3})\)?[-.]?([0-9]{3})[-.]?([0-9]{4})\b')
        self.number_pattern = re.compile(r'\b\d+(?:\.\d+)?\b')
        self.special_char_pattern = re.compile(r'[^a-zA-Z0-9\s]')
        self.extra_whitespace_pattern = re.compile(r'\s+')
    
    def clean_text(self, text: str) -> str:
        """Apply comprehensive text cleaning"""
        if not isinstance(text, str):
            return str(text)
        
        # Normalize unicode
        if self.config.normalize_unicode:
            text = unicodedata.normalize('NFKD', text)
        
        # Replace URLs with placeholder
        text = self.url_pattern.sub(' URL ', text)
        
        # Replace emails with placeholder
        text = self.email_pattern.sub(' EMAIL ', text)
        
        # Replace phone numbers with placeholder
        text = self.phone_pattern.sub(' PHONE ', text)
        
        # Remove or replace numbers
        if self.config.remove_numbers:
            text = self.number_pattern.sub(' ', text)
        else:
            text = self.number_pattern.sub(' NUMBER ', text)
        
        # Convert to lowercase
        if self.config.lowercase:
            text = text.lower()
        
        # Remove punctuation
        if self.config.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove special characters
        if self.config.remove_special_chars:
            text = self.special_char_pattern.sub(' ', text)
        
        # Remove extra whitespace
        if self.config.remove_extra_whitespace:
            text = self.extra_whitespace_pattern.sub(' ', text).strip()
        
        return text
    
    def clean_batch(self, texts: List[str]) -> List[str]:
        """Clean a batch of texts"""
        return [self.clean_text(text) for text in texts]

class AdvancedTokenizer:
    """Advanced tokenization with multiple backends"""
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        
        # Initialize tokenizers
        if config.tokenization_method == "spacy" and SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.warning("spaCy model not found. Falling back to NLTK.")
                self.config.tokenization_method = "nltk"
        
        # Initialize stemmers and lemmatizers
        if config.use_stemming:
            if config.stemmer_type == "porter":
                self.stemmer = PorterStemmer()
            elif config.stemmer_type == "snowball":
                self.stemmer = SnowballStemmer("english")
            else:
                self.stemmer = PorterStemmer()
        
        if config.use_lemmatization:
            if config.lemmatizer_type == "wordnet":
                self.lemmatizer = WordNetLemmatizer()
            # spaCy lemmatizer is handled in the spaCy pipeline
        
        # Initialize stopwords
        try:
            self.stop_words = set(stopwords.words(config.stopwords_language))
            self.stop_words.update(config.custom_stopwords)
        except Exception as e:
            logger.warning(f"Error loading stopwords: {str(e)}")
            self.stop_words = set(config.custom_stopwords)
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text using configured method"""
        if self.config.tokenization_method == "spacy" and hasattr(self, 'nlp'):
            return self._spacy_tokenize(text)
        elif self.config.tokenization_method == "nltk":
            return self._nltk_tokenize(text)
        else:
            return self._simple_tokenize(text)
    
    def _spacy_tokenize(self, text: str) -> List[str]:
        """Tokenize using spaCy"""
        doc = self.nlp(text)
        tokens = []
        
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            
            # Get token text
            token_text = token.text.lower() if self.config.lowercase else token.text
            
            # Apply stemming/lemmatization
            if self.config.use_lemmatization:
                token_text = token.lemma_
            elif self.config.use_stemming:
                token_text = self.stemmer.stem(token_text)
            
            # Remove stopwords
            if self.config.remove_stopwords and token_text in self.stop_words:
                continue
            
            tokens.append(token_text)
        
        return tokens
    
    def _nltk_tokenize(self, text: str) -> List[str]:
        """Tokenize using NLTK"""
        tokens = word_tokenize(text)
        processed_tokens = []
        
        for token in tokens:
            # Skip punctuation
            if token in string.punctuation:
                continue
            
            # Convert to lowercase
            if self.config.lowercase:
                token = token.lower()
            
            # Remove stopwords
            if self.config.remove_stopwords and token in self.stop_words:
                continue
            
            # Apply stemming/lemmatization
            if self.config.use_lemmatization and hasattr(self, 'lemmatizer'):
                token = self.lemmatizer.lemmatize(token)
            elif self.config.use_stemming and hasattr(self, 'stemmer'):
                token = self.stemmer.stem(token)
            
            processed_tokens.append(token)
        
        return processed_tokens
    
    def _simple_tokenize(self, text: str) -> List[str]:
        """Simple whitespace tokenization"""
        tokens = text.split()
        processed_tokens = []
        
        for token in tokens:
            # Convert to lowercase
            if self.config.lowercase:
                token = token.lower()
            
            # Remove stopwords
            if self.config.remove_stopwords and token in self.stop_words:
                continue
            
            # Apply stemming/lemmatization
            if self.config.use_lemmatization and hasattr(self, 'lemmatizer'):
                token = self.lemmatizer.lemmatize(token)
            elif self.config.use_stemming and hasattr(self, 'stemmer'):
                token = self.stemmer.stem(token)
            
            processed_tokens.append(token)
        
        return processed_tokens
    
    def tokenize_batch(self, texts: List[str]) -> List[List[str]]:
        """Tokenize a batch of texts"""
        return [self.tokenize(text) for text in texts]

class LinguisticFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract linguistic features from text"""
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        
        # Initialize sentiment analyzer
        if config.extract_sentiment:
            try:
                self.sentiment_analyzer = SentimentIntensityAnalyzer()
            except Exception as e:
                logger.warning(f"Error initializing sentiment analyzer: {str(e)}")
                self.sentiment_analyzer = None
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        """Extract linguistic features from texts"""
        features = []
        
        for text in X:
            text_features = self._extract_text_features(text)
            features.append(text_features)
        
        return np.array(features)
    
    def _extract_text_features(self, text: str) -> List[float]:
        """Extract features from a single text"""
        features = []
        
        # Basic text statistics
        features.extend(self._extract_basic_stats(text))
        
        # POS tag features
        if self.config.extract_pos_tags:
            features.extend(self._extract_pos_features(text))
        
        # Named entity features
        if self.config.extract_named_entities:
            features.extend(self._extract_ne_features(text))
        
        # Sentiment features
        if self.config.extract_sentiment:
            features.extend(self._extract_sentiment_features(text))
        
        # Readability features
        if self.config.extract_readability:
            features.extend(self._extract_readability_features(text))
        
        return features
    
    def _extract_basic_stats(self, text: str) -> List[float]:
        """Extract basic text statistics"""
        # Character-level features
        char_count = len(text)
        char_count_no_spaces = len(text.replace(' ', ''))
        
        # Word-level features
        words = text.split()
        word_count = len(words)
        avg_word_length = np.mean([len(word) for word in words]) if words else 0
        
        # Sentence-level features
        sentences = sent_tokenize(text)
        sentence_count = len(sentences)
        avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
        
        # Punctuation features
        punctuation_count = sum(1 for char in text if char in string.punctuation)
        punctuation_ratio = punctuation_count / char_count if char_count > 0 else 0
        
        # Uppercase features
        uppercase_count = sum(1 for char in text if char.isupper())
        uppercase_ratio = uppercase_count / char_count if char_count > 0 else 0
        
        return [
            char_count, char_count_no_spaces, word_count, avg_word_length,
            sentence_count, avg_sentence_length, punctuation_count, punctuation_ratio,
            uppercase_count, uppercase_ratio
        ]
    
    def _extract_pos_features(self, text: str) -> List[float]:
        """Extract POS tag features"""
        try:
            words = word_tokenize(text)
            pos_tags = pos_tag(words)
            
            # Count different POS tags
            pos_counts = Counter([tag for word, tag in pos_tags])
            total_tags = len(pos_tags)
            
            # Common POS tag ratios
            noun_ratio = (pos_counts.get('NN', 0) + pos_counts.get('NNS', 0) + 
                         pos_counts.get('NNP', 0) + pos_counts.get('NNPS', 0)) / total_tags if total_tags > 0 else 0
            
            verb_ratio = (pos_counts.get('VB', 0) + pos_counts.get('VBD', 0) + 
                         pos_counts.get('VBG', 0) + pos_counts.get('VBN', 0) + 
                         pos_counts.get('VBP', 0) + pos_counts.get('VBZ', 0)) / total_tags if total_tags > 0 else 0
            
            adj_ratio = (pos_counts.get('JJ', 0) + pos_counts.get('JJR', 0) + 
                        pos_counts.get('JJS', 0)) / total_tags if total_tags > 0 else 0
            
            adv_ratio = (pos_counts.get('RB', 0) + pos_counts.get('RBR', 0) + 
                        pos_counts.get('RBS', 0)) / total_tags if total_tags > 0 else 0
            
            return [noun_ratio, verb_ratio, adj_ratio, adv_ratio]
        
        except Exception as e:
            logger.warning(f"Error extracting POS features: {str(e)}")
            return [0.0, 0.0, 0.0, 0.0]
    
    def _extract_ne_features(self, text: str) -> List[float]:
        """Extract named entity features"""
        try:
            words = word_tokenize(text)
            pos_tags = pos_tag(words)
            chunks = ne_chunk(pos_tags)
            
            # Count named entities
            ne_count = 0
            for chunk in chunks:
                if hasattr(chunk, 'label'):
                    ne_count += 1
            
            ne_ratio = ne_count / len(words) if len(words) > 0 else 0
            
            return [ne_count, ne_ratio]
        
        except Exception as e:
            logger.warning(f"Error extracting NE features: {str(e)}")
            return [0.0, 0.0]
    
    def _extract_sentiment_features(self, text: str) -> List[float]:
        """Extract sentiment features"""
        try:
            if self.sentiment_analyzer:
                # VADER sentiment
                vader_scores = self.sentiment_analyzer.polarity_scores(text)
                vader_features = [vader_scores['compound'], vader_scores['pos'], 
                                vader_scores['neu'], vader_scores['neg']]
            else:
                vader_features = [0.0, 0.0, 0.0, 0.0]
            
            # TextBlob sentiment (if available)
            if TEXTBLOB_AVAILABLE:
                blob = TextBlob(text)
                textblob_features = [blob.sentiment.polarity, blob.sentiment.subjectivity]
            else:
                textblob_features = [0.0, 0.0]
            
            return vader_features + textblob_features
        
        except Exception as e:
            logger.warning(f"Error extracting sentiment features: {str(e)}")
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    def _extract_readability_features(self, text: str) -> List[float]:
        """Extract readability features"""
        try:
            words = text.split()
            sentences = sent_tokenize(text)
            
            if not words or not sentences:
                return [0.0, 0.0, 0.0]
            
            # Average words per sentence
            avg_words_per_sentence = len(words) / len(sentences)
            
            # Average syllables per word (approximation)
            def count_syllables(word):
                word = word.lower()
                vowels = 'aeiouy'
                syllable_count = 0
                prev_char_was_vowel = False
                
                for char in word:
                    if char in vowels:
                        if not prev_char_was_vowel:
                            syllable_count += 1
                        prev_char_was_vowel = True
                    else:
                        prev_char_was_vowel = False
                
                # Handle silent 'e'
                if word.endswith('e') and syllable_count > 1:
                    syllable_count -= 1
                
                return max(1, syllable_count)
            
            total_syllables = sum(count_syllables(word) for word in words)
            avg_syllables_per_word = total_syllables / len(words)
            
            # Flesch Reading Ease (approximation)
            flesch_score = 206.835 - (1.015 * avg_words_per_sentence) - (84.6 * avg_syllables_per_word)
            
            return [avg_words_per_sentence, avg_syllables_per_word, flesch_score]
        
        except Exception as e:
            logger.warning(f"Error extracting readability features: {str(e)}")
            return [0.0, 0.0, 0.0]

class AdvancedVectorizer(BaseEstimator, TransformerMixin):
    """Advanced text vectorization with multiple methods"""
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self.vectorizers = {}
        self.is_fitted = False
        
        # Initialize vectorizers based on configuration
        if config.vectorization_method in ["tfidf", "hybrid"]:
            self.vectorizers['tfidf'] = TfidfVectorizer(
                max_features=config.max_features,
                min_df=config.min_df,
                max_df=config.max_df,
                ngram_range=config.ngram_range if config.use_ngrams else (1, 1),
                stop_words='english' if config.remove_stopwords else None
            )
        
        if config.vectorization_method in ["count", "hybrid"]:
            self.vectorizers['count'] = CountVectorizer(
                max_features=config.max_features,
                min_df=config.min_df,
                max_df=config.max_df,
                ngram_range=config.ngram_range if config.use_ngrams else (1, 1),
                stop_words='english' if config.remove_stopwords else None
            )
        
        if config.vectorization_method in ["hashing", "hybrid"]:
            self.vectorizers['hashing'] = HashingVectorizer(
                n_features=config.max_features,
                ngram_range=config.ngram_range if config.use_ngrams else (1, 1),
                stop_words='english' if config.remove_stopwords else None
            )
    
    def fit(self, X, y=None):
        """Fit vectorizers on training data"""
        # Convert tokenized texts back to strings if needed
        if isinstance(X[0], list):
            X_strings = [' '.join(tokens) for tokens in X]
        else:
            X_strings = X
        
        # Fit each vectorizer
        for name, vectorizer in self.vectorizers.items():
            try:
                vectorizer.fit(X_strings)
                logger.info(f"Fitted {name} vectorizer")
            except Exception as e:
                logger.error(f"Error fitting {name} vectorizer: {str(e)}")
        
        self.is_fitted = True
        return self
    
    def transform(self, X):
        """Transform texts to feature vectors"""
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transform")
        
        # Convert tokenized texts back to strings if needed
        if isinstance(X[0], list):
            X_strings = [' '.join(tokens) for tokens in X]
        else:
            X_strings = X
        
        # Transform using each vectorizer
        feature_matrices = []
        
        for name, vectorizer in self.vectorizers.items():
            try:
                features = vectorizer.transform(X_strings)
                feature_matrices.append(features)
                logger.debug(f"Transformed using {name} vectorizer: {features.shape}")
            except Exception as e:
                logger.error(f"Error transforming with {name} vectorizer: {str(e)}")
        
        # Combine feature matrices if using hybrid approach
        if len(feature_matrices) > 1:
            from scipy.sparse import hstack
            combined_features = hstack(feature_matrices)
            return combined_features
        elif len(feature_matrices) == 1:
            return feature_matrices[0]
        else:
            raise ValueError("No vectorizers successfully transformed the data")

class AdvancedPreprocessingSystem:
    """Comprehensive text preprocessing and feature engineering system"""
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        
        # Initialize components
        self.text_cleaner = TextCleaner(config)
        self.tokenizer = AdvancedTokenizer(config)
        self.linguistic_extractor = LinguisticFeatureExtractor(config)
        self.vectorizer = AdvancedVectorizer(config)
        
        # Initialize dimensionality reduction
        if config.use_dimensionality_reduction:
            if config.reduction_method == "pca":
                self.dim_reducer = PCA(n_components=config.n_components)
            elif config.reduction_method == "svd":
                self.dim_reducer = TruncatedSVD(n_components=config.n_components)
            elif config.reduction_method == "lda":
                self.dim_reducer = LatentDirichletAllocation(n_components=config.n_components)
            else:
                self.dim_reducer = TruncatedSVD(n_components=config.n_components)
        
        # Initialize feature selection
        if config.use_feature_selection:
            if config.selection_method == "chi2":
                self.feature_selector = SelectKBest(chi2, k=config.k_best_features)
            elif config.selection_method == "mutual_info":
                self.feature_selector = SelectKBest(mutual_info_classif, k=config.k_best_features)
            else:
                self.feature_selector = SelectKBest(chi2, k=config.k_best_features)
        
        # Initialize scaler
        if config.use_scaling:
            if config.scaling_method == "standard":
                self.scaler = StandardScaler()
            elif config.scaling_method == "minmax":
                self.scaler = MinMaxScaler()
            elif config.scaling_method == "robust":
                self.scaler = RobustScaler()
            else:
                self.scaler = StandardScaler()
        
        self.is_fitted = False
        self.feature_names = []
    
    def fit(self, X: List[str], y: Optional[np.ndarray] = None):
        """Fit preprocessing pipeline on training data"""
        logger.info("Fitting preprocessing pipeline...")
        
        # Step 1: Clean texts
        logger.info("Cleaning texts...")
        cleaned_texts = self.text_cleaner.clean_batch(X)
        
        # Step 2: Tokenize
        logger.info("Tokenizing texts...")
        tokenized_texts = self.tokenizer.tokenize_batch(cleaned_texts)
        
        # Step 3: Fit vectorizer
        logger.info("Fitting vectorizer...")
        self.vectorizer.fit(tokenized_texts)
        
        # Step 4: Transform to get initial features
        text_features = self.vectorizer.transform(tokenized_texts)
        
        # Step 5: Extract linguistic features
        if self.config.extract_linguistic_features:
            logger.info("Extracting linguistic features...")
            linguistic_features = self.linguistic_extractor.fit_transform(cleaned_texts)
            
            # Combine text and linguistic features
            from scipy.sparse import hstack, csr_matrix
            if hasattr(text_features, 'toarray'):
                text_features_dense = text_features.toarray()
            else:
                text_features_dense = text_features
            
            combined_features = np.hstack([text_features_dense, linguistic_features])
            combined_features = csr_matrix(combined_features)
        else:
            combined_features = text_features
        
        # Step 6: Feature selection
        if self.config.use_feature_selection and y is not None:
            logger.info("Performing feature selection...")
            # Convert sparse matrix to dense for feature selection
            if hasattr(combined_features, 'toarray'):
                features_dense = combined_features.toarray()
            else:
                features_dense = combined_features
            
            self.feature_selector.fit(features_dense, y)
            selected_features = self.feature_selector.transform(features_dense)
        else:
            selected_features = combined_features
        
        # Step 7: Dimensionality reduction
        if self.config.use_dimensionality_reduction:
            logger.info("Performing dimensionality reduction...")
            if hasattr(selected_features, 'toarray'):
                features_for_reduction = selected_features.toarray()
            else:
                features_for_reduction = selected_features
            
            self.dim_reducer.fit(features_for_reduction)
            reduced_features = self.dim_reducer.transform(features_for_reduction)
        else:
            reduced_features = selected_features
        
        # Step 8: Scaling
        if self.config.use_scaling:
            logger.info("Fitting scaler...")
            if hasattr(reduced_features, 'toarray'):
                features_for_scaling = reduced_features.toarray()
            else:
                features_for_scaling = reduced_features
            
            self.scaler.fit(features_for_scaling)
        
        self.is_fitted = True
        logger.info("Preprocessing pipeline fitted successfully!")
        
        return self
    
    def transform(self, X: List[str]) -> np.ndarray:
        """Transform texts using fitted preprocessing pipeline"""
        if not self.is_fitted:
            raise ValueError("Preprocessing pipeline must be fitted before transform")
        
        logger.info(f"Transforming {len(X)} texts...")
        
        # Step 1: Clean texts
        cleaned_texts = self.text_cleaner.clean_batch(X)
        
        # Step 2: Tokenize
        tokenized_texts = self.tokenizer.tokenize_batch(cleaned_texts)
        
        # Step 3: Vectorize
        text_features = self.vectorizer.transform(tokenized_texts)
        
        # Step 4: Extract linguistic features
        if self.config.extract_linguistic_features:
            linguistic_features = self.linguistic_extractor.transform(cleaned_texts)
            
            # Combine features
            from scipy.sparse import hstack, csr_matrix
            if hasattr(text_features, 'toarray'):
                text_features_dense = text_features.toarray()
            else:
                text_features_dense = text_features
            
            combined_features = np.hstack([text_features_dense, linguistic_features])
            combined_features = csr_matrix(combined_features)
        else:
            combined_features = text_features
        
        # Step 5: Feature selection
        if self.config.use_feature_selection and hasattr(self, 'feature_selector'):
            if hasattr(combined_features, 'toarray'):
                features_dense = combined_features.toarray()
            else:
                features_dense = combined_features
            
            selected_features = self.feature_selector.transform(features_dense)
        else:
            selected_features = combined_features
        
        # Step 6: Dimensionality reduction
        if self.config.use_dimensionality_reduction and hasattr(self, 'dim_reducer'):
            if hasattr(selected_features, 'toarray'):
                features_for_reduction = selected_features.toarray()
            else:
                features_for_reduction = selected_features
            
            reduced_features = self.dim_reducer.transform(features_for_reduction)
        else:
            reduced_features = selected_features
        
        # Step 7: Scaling
        if self.config.use_scaling and hasattr(self, 'scaler'):
            if hasattr(reduced_features, 'toarray'):
                features_for_scaling = reduced_features.toarray()
            else:
                features_for_scaling = reduced_features
            
            scaled_features = self.scaler.transform(features_for_scaling)
        else:
            scaled_features = reduced_features
        
        # Ensure output is numpy array
        if hasattr(scaled_features, 'toarray'):
            final_features = scaled_features.toarray()
        else:
            final_features = np.array(scaled_features)
        
        logger.info(f"Transformation complete. Output shape: {final_features.shape}")
        
        return final_features
    
    def fit_transform(self, X: List[str], y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit preprocessing pipeline and transform data"""
        return self.fit(X, y).transform(X)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names after preprocessing"""
        feature_names = []
        
        # Add vectorizer feature names
        if hasattr(self.vectorizer, 'vectorizers'):
            for name, vectorizer in self.vectorizer.vectorizers.items():
                if hasattr(vectorizer, 'get_feature_names_out'):
                    names = vectorizer.get_feature_names_out()
                    feature_names.extend([f"{name}_{fname}" for fname in names])
        
        # Add linguistic feature names
        if self.config.extract_linguistic_features:
            linguistic_names = [
                'char_count', 'char_count_no_spaces', 'word_count', 'avg_word_length',
                'sentence_count', 'avg_sentence_length', 'punctuation_count', 'punctuation_ratio',
                'uppercase_count', 'uppercase_ratio', 'noun_ratio', 'verb_ratio', 'adj_ratio', 'adv_ratio',
                'ne_count', 'ne_ratio', 'vader_compound', 'vader_pos', 'vader_neu', 'vader_neg',
                'textblob_polarity', 'textblob_subjectivity', 'avg_words_per_sentence',
                'avg_syllables_per_word', 'flesch_score'
            ]
            feature_names.extend(linguistic_names)
        
        return feature_names
    
    def save_pipeline(self, filepath: str):
        """Save preprocessing pipeline"""
        pipeline_data = {
            'config': self.config,
            'text_cleaner': self.text_cleaner,
            'tokenizer': self.tokenizer,
            'linguistic_extractor': self.linguistic_extractor,
            'vectorizer': self.vectorizer,
            'is_fitted': self.is_fitted
        }
        
        # Add fitted components
        if hasattr(self, 'feature_selector'):
            pipeline_data['feature_selector'] = self.feature_selector
        if hasattr(self, 'dim_reducer'):
            pipeline_data['dim_reducer'] = self.dim_reducer
        if hasattr(self, 'scaler'):
            pipeline_data['scaler'] = self.scaler
        
        with open(filepath, 'wb') as f:
            pickle.dump(pipeline_data, f)
        
        logger.info(f"Preprocessing pipeline saved to {filepath}")
    
    @classmethod
    def load_pipeline(cls, filepath: str):
        """Load preprocessing pipeline"""
        with open(filepath, 'rb') as f:
            pipeline_data = pickle.load(f)
        
        # Create instance
        instance = cls(pipeline_data['config'])
        
        # Restore components
        instance.text_cleaner = pipeline_data['text_cleaner']
        instance.tokenizer = pipeline_data['tokenizer']
        instance.linguistic_extractor = pipeline_data['linguistic_extractor']
        instance.vectorizer = pipeline_data['vectorizer']
        instance.is_fitted = pipeline_data['is_fitted']
        
        # Restore fitted components
        if 'feature_selector' in pipeline_data:
            instance.feature_selector = pipeline_data['feature_selector']
        if 'dim_reducer' in pipeline_data:
            instance.dim_reducer = pipeline_data['dim_reducer']
        if 'scaler' in pipeline_data:
            instance.scaler = pipeline_data['scaler']
        
        logger.info(f"Preprocessing pipeline loaded from {filepath}")
        return instance

def main():
    """Demonstration of advanced preprocessing system"""
    # Configuration
    config = PreprocessingConfig(
        lowercase=True,
        remove_punctuation=True,
        remove_stopwords=True,
        use_lemmatization=True,
        use_ngrams=True,
        ngram_range=(1, 3),
        vectorization_method="hybrid",
        max_features=5000,
        extract_pos_tags=True,
        extract_named_entities=True,
        extract_sentiment=True,
        extract_readability=True,
        extract_linguistic_features=True,
        use_dimensionality_reduction=True,
        reduction_method="svd",
        n_components=300,
        use_feature_selection=True,
        selection_method="chi2",
        k_best_features=2000,
        use_scaling=True,
        scaling_method="standard"
    )
    
    # Initialize preprocessing system
    preprocessing_system = AdvancedPreprocessingSystem(config)
    
    logger.info("Advanced preprocessing system initialized!")
    logger.info("Features included:")
    logger.info("- Advanced text cleaning (URLs, emails, phones, unicode normalization)")
    logger.info("- Multiple tokenization methods (NLTK, spaCy, simple)")
    logger.info("- Stemming and lemmatization")
    logger.info("- N-gram extraction")
    logger.info("- Multiple vectorization methods (TF-IDF, Count, Hashing, Hybrid)")
    logger.info("- Linguistic feature extraction (POS tags, NER, sentiment, readability)")
    logger.info("- Dimensionality reduction (PCA, SVD, LDA)")
    logger.info("- Feature selection (Chi2, Mutual Information)")
    logger.info("- Feature scaling (Standard, MinMax, Robust)")
    logger.info("")
    logger.info("To use this system:")
    logger.info("1. Call preprocessing_system.fit(X_train, y_train)")
    logger.info("2. Transform data with preprocessing_system.transform(X_test)")
    logger.info("3. Save/load pipeline with save_pipeline() and load_pipeline()")
    
    return preprocessing_system

if __name__ == "__main__":
    preprocessing_system = main()