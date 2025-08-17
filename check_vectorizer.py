import pickle
import numpy as np

# Load the model
with open('evaluation_results/final_aligned_model_20250815_162547.pkl', 'rb') as f:
    model_data = pickle.load(f)

vectorizer = model_data['tfidf_vectorizer']
classifier = model_data['classifier']

print("TfidfVectorizer parameters:")
print(f"  max_features: {vectorizer.max_features}")
print(f"  ngram_range: {vectorizer.ngram_range}")
print(f"  min_df: {vectorizer.min_df}")
print(f"  max_df: {vectorizer.max_df}")
print(f"  stop_words: {vectorizer.stop_words}")
print(f"  lowercase: {vectorizer.lowercase}")
print(f"  analyzer: {vectorizer.analyzer}")
print(f"  token_pattern: {vectorizer.token_pattern}")
print(f"  vocabulary size: {len(vectorizer.vocabulary_)}")

print(f"\nClassifier expects {classifier.n_features_in_} features")
print(f"Classes: {classifier.classes_}")

# Test with a simple text
test_text = "hello world"
vectorized = vectorizer.transform([test_text])
print(f"\nTest vectorization of '{test_text}':")
print(f"  Shape: {vectorized.shape}")
print(f"  Features: {vectorized.shape[1]}")