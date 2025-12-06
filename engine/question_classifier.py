"""
Question Classifier Module
Uses transformer-based ML model to classify questions into categories
"""

import torch
import numpy as np
from typing import Dict, Tuple
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import logging

logger = logging.getLogger(__name__)


class QuestionClassifier:
    """ML-based question classifier using transformers."""
    
    # Question type categories
    QUESTION_TYPES = {
        0: "SIZE_DIMENSION",
        1: "MATERIAL_COMPOSITION",
        2: "CARE_INSTRUCTIONS",
        3: "COMPATIBILITY",
        4: "COLOR_STYLE",
        5: "WARRANTY_RETURN",
        6: "GENERAL"
    }
    
    # Keywords for rule-based fallback
    TYPE_KEYWORDS = {
        "SIZE_DIMENSION": [
            "size", "fit", "measurement", "dimension", "length", "width", 
            "height", "how big", "how tall", "how long", "how wide", "inches",
            "feet", "cm", "meter", "diameter", "capacity", "volume", "weight"
        ],
        "MATERIAL_COMPOSITION": [
            "material", "made of", "fabric", "composition", "fiber", "content",
            "what is it made", "constructed", "polyester", "cotton", "leather",
            "plastic", "metal", "wood", "glass", "stainless steel"
        ],
        "CARE_INSTRUCTIONS": [
            "wash", "clean", "care", "maintain", "maintenance", "dry", "iron",
            "bleach", "dishwasher", "machine wash", "hand wash", "spot clean",
            "laundry", "cleaning instructions"
        ],
        "COMPATIBILITY": [
            "compatible", "work with", "fit with", "fit in", "fits", "suitable for",
            "use with", "attach to", "connect", "works on", "compatible with"
        ],
        "COLOR_STYLE": [
            "color", "colour", "style", "design", "pattern", "look like",
            "appearance", "finish", "shade", "hue", "what does it look"
        ],
        "WARRANTY_RETURN": [
            "warranty", "guarantee", "return", "refund", "exchange", "policy",
            "covered", "protection plan", "replacement"
        ]
    }
    
    def __init__(self, model_name: str = "distilbert-base-uncased", 
                 confidence_threshold: float = 0.75):
        """
        Initialize question classifier.
        
        Args:
            model_name: HuggingFace model name
            confidence_threshold: Minimum confidence for ML classification
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"QuestionClassifier initialized with device: {self.device}")
    
    def load_model(self, model_path: str = None):
        """
        Load pre-trained model or initialize new model.
        
        Args:
            model_path: Path to saved model (optional)
        """
        try:
            if model_path and torch.cuda.is_available():
                # Load fine-tuned model
                logger.info(f"Loading model from {model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_path, 
                    num_labels=len(self.QUESTION_TYPES)
                )
            else:
                # Use base model with zero-shot capability
                logger.info(f"Loading base model: {self.model_name}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                # For now, we'll use rule-based classification
                self.model = None
            
            if self.model:
                self.model.to(self.device)
                self.model.eval()
                
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.warning(f"Could not load ML model: {e}. Using rule-based classification.")
            self.model = None
    
    def classify_with_ml(self, question: str) -> Tuple[str, float]:
        """
        Classify question using ML model.
        
        Args:
            question: Question text
            
        Returns:
            Tuple of (question_type, confidence)
        """
        if not self.model or not self.tokenizer:
            return None, 0.0
        
        try:
            # Tokenize
            inputs = self.tokenizer(
                question,
                return_tensors="pt",
                truncation=True,
                max_length=128,
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
                
                confidence, predicted_class = torch.max(probabilities, dim=-1)
                confidence = confidence.item()
                predicted_class = predicted_class.item()
            
            question_type = self.QUESTION_TYPES[predicted_class]
            
            logger.debug(f"ML Classification: {question_type} (confidence: {confidence:.2f})")
            
            return question_type, confidence
            
        except Exception as e:
            logger.error(f"ML classification error: {e}")
            return None, 0.0
    
    def classify_with_rules(self, question: str) -> Tuple[str, float]:
        """
        Classify question using rule-based keyword matching.
        
        Args:
            question: Question text
            
        Returns:
            Tuple of (question_type, confidence)
        """
        question_lower = question.lower()
        
        # Count keyword matches for each type
        type_scores = {}
        
        for q_type, keywords in self.TYPE_KEYWORDS.items():
            score = sum(1 for keyword in keywords if keyword in question_lower)
            if score > 0:
                type_scores[q_type] = score
        
        if not type_scores:
            return "GENERAL", 0.5
        
        # Get type with highest score
        best_type = max(type_scores, key=type_scores.get)
        max_score = type_scores[best_type]
        
        # Normalize confidence (max 3 keywords = 1.0 confidence)
        confidence = min(max_score / 3.0, 1.0)
        
        logger.debug(f"Rule Classification: {best_type} (confidence: {confidence:.2f})")
        
        return best_type, confidence
    
    def classify(self, question: str) -> Dict[str, any]:
        """
        Classify question using ML model with rule-based fallback.
        
        Args:
            question: Question text
            
        Returns:
            Dict with question_type, confidence, and method
        """
        if not question or not question.strip():
            return {
                "question_type": "GENERAL",
                "confidence": 0.0,
                "method": "default"
            }
        
        # Try ML classification first
        ml_type, ml_confidence = self.classify_with_ml(question)
        
        # Use ML if confidence is high enough
        if ml_type and ml_confidence >= self.confidence_threshold:
            return {
                "question_type": ml_type,
                "confidence": ml_confidence,
                "method": "ml"
            }
        
        # Fallback to rule-based classification
        rule_type, rule_confidence = self.classify_with_rules(question)
        
        return {
            "question_type": rule_type,
            "confidence": rule_confidence,
            "method": "rules"
        }
    
    def batch_classify(self, questions: list) -> list:
        """
        Classify multiple questions.
        
        Args:
            questions: List of question texts
            
        Returns:
            List of classification results
        """
        return [self.classify(q) for q in questions]
