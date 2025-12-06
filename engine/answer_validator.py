"""
Answer Validator Module
Enforces business rules and quality standards for generated answers
"""

import re
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class AnswerValidator:
    """Validates generated answers against business rules."""
    
    # Forbidden patterns (regex)
    FORBIDDEN_PATTERNS = [
        r'^[A-Za-z\s]+:\s*[A-Za-z0-9,\s]+$',  # "Attribute: Value" pattern
        r'^Based on the description,.*',       # Generic prefix
        r'^\d+%\s+[A-Za-z]+,\s*\d',           # Raw data dump pattern like "100% Polyester, 10"
        r'^[A-Z][a-z]+:\s*.+,\s*[A-Z][a-z]+:',  # Multiple "Key: Value" pairs
    ]
    
    # Forbidden phrases
    FORBIDDEN_PHRASES = [
        "This product features quality design",
        "This product features Memory Foam",
        "Based on the description",
        "This is a great product",
        "quality design",
        "features quality",
        "According to the specifications",
        "As per the details",
    ]
    
    # Generic/vague phrases that should trigger fallback
    GENERIC_PHRASES = [
        "this product is good",
        "this item is nice",
        "great quality",
        "excellent product",
        "highly recommended",
    ]
    
    def __init__(self, config: Dict = None):
        """
        Initialize answer validator.
        
        Args:
            config: Configuration dict with validation rules
        """
        self.config = config or {}
        
        # Load validation parameters
        validation_config = self.config.get('validation', {})
        self.min_length = validation_config.get('min_sentence_length', 15)
        self.max_length = validation_config.get('max_sentence_length', 300)
        self.require_complete_sentence = validation_config.get('require_complete_sentence', True)
        self.min_word_count = validation_config.get('min_word_count', 5)
        
        # Load custom patterns/phrases if provided
        custom_patterns = validation_config.get('forbidden_patterns', [])
        custom_phrases = validation_config.get('forbidden_phrases', [])
        
        self.forbidden_patterns = self.FORBIDDEN_PATTERNS + custom_patterns
        self.forbidden_phrases = self.FORBIDDEN_PHRASES + custom_phrases
        
        logger.info("AnswerValidator initialized")
    
    def check_length(self, answer: str) -> Tuple[bool, str]:
        """
        Check if answer length is within acceptable range.
        
        Args:
            answer: Answer text
            
        Returns:
            Tuple of (is_valid, reason)
        """
        if not answer:
            return False, "Empty answer"
        
        length = len(answer.strip())
        
        if length < self.min_length:
            return False, f"Answer too short ({length} chars, min {self.min_length})"
        
        if length > self.max_length:
            return False, f"Answer too long ({length} chars, max {self.max_length})"
        
        return True, ""
    
    def check_sentence_structure(self, answer: str) -> Tuple[bool, str]:
        """
        Check if answer is a complete, grammatical sentence.
        
        Args:
            answer: Answer text
            
        Returns:
            Tuple of (is_valid, reason)
        """
        if not self.require_complete_sentence:
            return True, ""
        
        # Skip fallback messages
        if answer in ["Needs BUs Intervention", "Please refer to the Size Chart & Size Guide information on the product page for detailed sizing.", "Please refer to the Size Chart & Size Guide information."]:
            return True, ""
        
        answer = answer.strip()
        
        # Should start with capital letter
        if not answer[0].isupper():
            return False, "Does not start with capital letter"
        
        # Should end with proper punctuation
        if not answer[-1] in '.!?':
            return False, "Missing ending punctuation"
        
        # Should not be all caps
        if answer.isupper():
            return False, "All caps text"
        
        # Should have minimum word count
        word_count = len(answer.split())
        if word_count < self.min_word_count:
            return False, f"Too few words ({word_count}, minimum {self.min_word_count})"
        
        # Should not be just numbers and units (raw data)
        if re.match(r'^\d+[\s\w,/-]+\.$', answer):
            return False, "Appears to be raw data, not a sentence"
        
        return True, ""
        if ' ' not in answer:
            return False, "Single word answer"
        
        return True, ""
    
    def check_forbidden_patterns(self, answer: str) -> Tuple[bool, str]:
        """
        Check if answer matches forbidden patterns.
        
        Args:
            answer: Answer text
            
        Returns:
            Tuple of (is_valid, reason)
        """
        for pattern in self.forbidden_patterns:
            if re.search(pattern, answer):
                return False, f"Matches forbidden pattern: {pattern}"
        
        return True, ""
    
    def check_forbidden_phrases(self, answer: str) -> Tuple[bool, str]:
        """
        Check if answer contains forbidden phrases.
        
        Args:
            answer: Answer text
            
        Returns:
            Tuple of (is_valid, reason)
        """
        answer_lower = answer.lower()
        
        for phrase in self.forbidden_phrases:
            if phrase.lower() in answer_lower:
                return False, f"Contains forbidden phrase: '{phrase}'"
        
        return True, ""
    
    def check_generic_answer(self, answer: str) -> Tuple[bool, str]:
        """
        Check if answer is too generic or vague.
        
        Args:
            answer: Answer text
            
        Returns:
            Tuple of (is_valid, reason)
        """
        answer_lower = answer.lower()
        
        for phrase in self.GENERIC_PHRASES:
            if phrase in answer_lower:
                return False, f"Generic answer: contains '{phrase}'"
        
        return True, ""
    
    def is_raw_data_dump(self, answer: str) -> bool:
        """
        Check if answer is a raw data dump (e.g., "100% Polyester, 10 Inches").
        
        Args:
            answer: Answer text
            
        Returns:
            True if answer is a raw data dump
        """
        # Check for multiple comma-separated values without context
        if answer.count(',') >= 2:
            # Check if it's just values without sentence structure
            # Look for patterns like "Value1, Value2, Value3" without verbs
            words = answer.split()
            
            # If very short and has commas, likely raw data
            if len(words) <= 5 and ',' in answer:
                return True
            
            # Check if starts with a number or percentage
            if re.match(r'^\d+%?\s+\w+,', answer):
                return True
        
        # Check for colon-based attribute dumps like "Material: Cotton, Size: Large"
        if answer.count(':') >= 2:
            return True
        
        return False
    
    def validate(self, answer: str, question: str = None) -> Dict[str, any]:
        """
        Validate answer against all business rules.
        
        Args:
            answer: Answer text to validate
            question: Original question (optional, for context)
            
        Returns:
            Dict with validation results
        """
        if not answer:
            return {
                "is_valid": False,
                "reason": "Empty answer",
                "needs_fallback": True
            }
        
        answer = answer.strip()
        
        # Run all validation checks
        checks = [
            self.check_length(answer),
            self.check_sentence_structure(answer),
            self.check_forbidden_patterns(answer),
            self.check_forbidden_phrases(answer),
            self.check_generic_answer(answer),
        ]
        
        # Check if any validation failed
        for is_valid, reason in checks:
            if not is_valid:
                logger.warning(f"Validation failed: {reason}")
                return {
                    "is_valid": False,
                    "reason": reason,
                    "needs_fallback": True
                }
        
        # Check for raw data dump
        if self.is_raw_data_dump(answer):
            logger.warning("Validation failed: Raw data dump detected")
            return {
                "is_valid": False,
                "reason": "Raw data dump detected",
                "needs_fallback": True
            }
        
        # All checks passed
        logger.debug(f"Answer validated successfully: {answer[:50]}...")
        return {
            "is_valid": True,
            "reason": "",
            "needs_fallback": False
        }
    
    def should_use_fallback(self, answer: str, confidence: float,
                           min_confidence: float = 0.5) -> bool:
        """
        Determine if fallback message should be used.
        
        Args:
            answer: Generated answer
            confidence: Confidence score
            min_confidence: Minimum acceptable confidence
            
        Returns:
            True if fallback should be used
        """
        # Check validation
        validation = self.validate(answer)
        if not validation["is_valid"]:
            return True
        
        # Check confidence
        if confidence < min_confidence:
            logger.warning(f"Low confidence ({confidence:.2f}), using fallback")
            return True
        
        return False
    
    def get_fallback_message(self, question_type: str = None) -> str:
        """
        Get appropriate fallback message.
        
        Args:
            question_type: Type of question
            
        Returns:
            Fallback message
        """
        # Check for size-specific redirect
        if question_type == "SIZE_DIMENSION":
            return "Please refer to the Size Chart & Size Guide information on the product page for detailed sizing."
        
        # Default fallback
        return "Needs BUs Intervention"
