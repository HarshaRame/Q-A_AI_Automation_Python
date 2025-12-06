"""
Attribute Matcher Module
Uses semantic similarity and NLP to match questions with product attributes
"""

import numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer, util
import torch
import logging
import ssl
import os
import warnings

logger = logging.getLogger(__name__)

# Disable SSL verification for corporate environments with SSL inspection
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'

# Patch SSL context
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except:
    pass

# Suppress SSL warnings
warnings.filterwarnings('ignore')
try:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    # Monkey patch requests to disable SSL verification
    import requests
    from functools import partialmethod
    requests.Session.request = partialmethod(requests.Session.request, verify=False)
    requests.request = partialmethod(requests.request, verify=False)
except:
    pass


class AttributeMatcher:
    """Semantic similarity-based attribute matcher."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 similarity_threshold: float = 0.65):
        """
        Initialize attribute matcher.
        
        Args:
            model_name: Sentence transformer model name
            similarity_threshold: Minimum similarity score for matching
        """
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"AttributeMatcher initialized with device: {self.device}")
        self._load_model()
    
    def _load_model(self):
        """Load sentence transformer model."""
        try:
            logger.info(f"Loading sentence transformer: {self.model_name}")
            
            # Disable SSL verification warnings
            import warnings
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
            
            # Load model with SSL verification disabled
            self.model = SentenceTransformer(self.model_name, device=str(self.device))
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            logger.warning("Attempting to load with local_files_only=True")
            try:
                # Try loading from cache only
                self.model = SentenceTransformer(self.model_name, device=str(self.device), local_files_only=True)
                logger.info("Model loaded from cache successfully")
            except Exception as e2:
                logger.error(f"Failed to load from cache: {e2}")
                raise RuntimeError(
                    f"Could not load sentence transformer model. "
                    f"Please download manually or check network/SSL settings. "
                    f"Original error: {e}"
                )
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode text to embedding vector.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        if not text:
            return np.zeros(384)  # Default embedding size for MiniLM
        
        try:
            embedding = self.model.encode(text, convert_to_tensor=False)
            return embedding
        except Exception as e:
            logger.error(f"Encoding error: {e}")
            return np.zeros(384)
    
    def calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate semantic similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score (0-1)
        """
        try:
            # Encode both texts
            emb1 = self.model.encode(text1, convert_to_tensor=True)
            emb2 = self.model.encode(text2, convert_to_tensor=True)
            
            # Calculate cosine similarity
            similarity = util.cos_sim(emb1, emb2).item()
            
            return max(0.0, min(1.0, similarity))
            
        except Exception as e:
            logger.error(f"Similarity calculation error: {e}")
            return 0.0
    
    def find_relevant_attributes(self, question: str, 
                                 product_attributes: Dict[str, str],
                                 top_k: int = 5) -> List[Tuple[str, str, float]]:
        """
        Find product attributes most relevant to the question.
        
        Args:
            question: Question text
            product_attributes: Dict of attribute name -> value
            top_k: Number of top matches to return
            
        Returns:
            List of (attribute_name, attribute_value, similarity_score) tuples
        """
        if not question or not product_attributes:
            return []
        
        try:
            # Encode question
            question_embedding = self.model.encode(question, convert_to_tensor=True)
            
            # Prepare attribute texts for comparison
            attribute_texts = []
            attribute_keys = []
            
            for attr_name, attr_value in product_attributes.items():
                # Combine attribute name and value for better matching
                attr_text = f"{attr_name}: {attr_value}"
                attribute_texts.append(attr_text)
                attribute_keys.append((attr_name, attr_value))
            
            if not attribute_texts:
                return []
            
            # Encode all attributes
            attribute_embeddings = self.model.encode(attribute_texts, convert_to_tensor=True)
            
            # Calculate similarities
            similarities = util.cos_sim(question_embedding, attribute_embeddings)[0]
            
            # Get top-k matches
            top_indices = torch.argsort(similarities, descending=True)[:top_k]
            
            # Build results
            results = []
            for idx in top_indices:
                idx = idx.item()
                score = similarities[idx].item()
                
                # Only include if above threshold
                if score >= self.similarity_threshold:
                    attr_name, attr_value = attribute_keys[idx]
                    results.append((attr_name, attr_value, score))
            
            logger.debug(f"Found {len(results)} relevant attributes for question")
            
            return results
            
        except Exception as e:
            logger.error(f"Attribute matching error: {e}")
            return []
    
    def match_by_keywords(self, question: str, 
                         product_attributes: Dict[str, str]) -> List[Tuple[str, str, float]]:
        """
        Find attributes using keyword matching (fallback method).
        
        Args:
            question: Question text
            product_attributes: Dict of attribute name -> value
            
        Returns:
            List of (attribute_name, attribute_value, confidence) tuples
        """
        if not question or not product_attributes:
            return []
        
        question_lower = question.lower()
        results = []
        
        for attr_name, attr_value in product_attributes.items():
            attr_name_lower = attr_name.lower()
            
            # Check if attribute name appears in question
            if attr_name_lower in question_lower:
                confidence = 0.8
                results.append((attr_name, attr_value, confidence))
                continue
            
            # Check individual words
            attr_words = set(attr_name_lower.replace('_', ' ').replace('-', ' ').split())
            question_words = set(question_lower.split())
            
            overlap = attr_words.intersection(question_words)
            if overlap:
                confidence = len(overlap) / len(attr_words)
                if confidence >= 0.5:
                    results.append((attr_name, attr_value, confidence))
        
        # Sort by confidence
        results.sort(key=lambda x: x[2], reverse=True)
        
        return results[:5]  # Return top 5
    
    def get_best_match(self, question: str, 
                       product_attributes: Dict[str, str]) -> Tuple[str, str, float]:
        """
        Get the single best matching attribute for a question.
        
        Args:
            question: Question text
            product_attributes: Dict of attribute name -> value
            
        Returns:
            Tuple of (attribute_name, attribute_value, score) or (None, None, 0.0)
        """
        # Try semantic similarity first
        matches = self.find_relevant_attributes(question, product_attributes, top_k=1)
        
        if matches:
            return matches[0]
        
        # Fallback to keyword matching
        keyword_matches = self.match_by_keywords(question, product_attributes)
        
        if keyword_matches:
            return keyword_matches[0]
        
        return (None, None, 0.0)
    
    def has_relevant_attributes(self, question: str, 
                               product_attributes: Dict[str, str],
                               min_score: float = None) -> bool:
        """
        Check if product has any relevant attributes for the question.
        
        Args:
            question: Question text
            product_attributes: Dict of attribute name -> value
            min_score: Minimum similarity score (uses threshold if None)
            
        Returns:
            True if relevant attributes exist
        """
        if min_score is None:
            min_score = self.similarity_threshold
        
        matches = self.find_relevant_attributes(question, product_attributes, top_k=1)
        
        if matches and matches[0][2] >= min_score:
            return True
        
        # Check keyword matching as fallback
        keyword_matches = self.match_by_keywords(question, product_attributes)
        return len(keyword_matches) > 0
