"""
Text preprocessing utilities for AnswerFlow AI
Handles text cleaning, normalization, and NLP preprocessing
"""

import re
import string
from typing import List, Tuple
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class TextProcessor:
    """Utility class for text preprocessing and NLP operations."""
    
    def __init__(self):
        """Initialize text processor with stopwords."""
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Convert to string and lowercase
        text = str(text).lower().strip()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s?.!,\-]', '', text)
        
        return text.strip()
    
    def remove_stopwords(self, text: str) -> str:
        """
        Remove common stopwords from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with stopwords removed
        """
        if not text or not self.stop_words:
            return text
        
        words = text.split()
        filtered_words = [word for word in words if word.lower() not in self.stop_words]
        return ' '.join(filtered_words)
    
    def extract_keywords(self, text: str, min_length: int = 3) -> List[str]:
        """
        Extract important keywords from text.
        
        Args:
            text: Input text
            min_length: Minimum keyword length
            
        Returns:
            List of keywords
        """
        if not text:
            return []
        
        # Clean text
        cleaned = self.clean_text(text)
        
        # Tokenize
        try:
            words = word_tokenize(cleaned)
        except:
            words = cleaned.split()
        
        # Filter keywords
        keywords = [
            word for word in words 
            if len(word) >= min_length 
            and word.lower() not in self.stop_words
            and not word.isdigit()
        ]
        
        return list(set(keywords))
    
    def correct_spelling(self, text: str) -> str:
        """
        Apply basic spelling correction using TextBlob.
        
        Args:
            text: Input text
            
        Returns:
            Text with corrected spelling
        """
        if not text:
            return ""
        
        try:
            blob = TextBlob(text)
            return str(blob.correct())
        except:
            return text
    
    def get_sentiment(self, text: str) -> Tuple[float, float]:
        """
        Get sentiment polarity and subjectivity.
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (polarity, subjectivity)
            polarity: -1 (negative) to 1 (positive)
            subjectivity: 0 (objective) to 1 (subjective)
        """
        if not text:
            return (0.0, 0.0)
        
        try:
            blob = TextBlob(text)
            return (blob.sentiment.polarity, blob.sentiment.subjectivity)
        except:
            return (0.0, 0.0)
    
    def is_question(self, text: str) -> bool:
        """
        Check if text is a question.
        
        Args:
            text: Input text
            
        Returns:
            True if text is a question
        """
        if not text:
            return False
        
        text = text.strip()
        
        # Check for question mark
        if '?' in text:
            return True
        
        # Check for question words at the start
        question_words = ['what', 'when', 'where', 'who', 'why', 'how', 'is', 'are', 'can', 'does', 'do', 'will', 'would', 'could', 'should']
        first_word = text.split()[0].lower() if text.split() else ""
        
        return first_word in question_words
    
    def extract_question_type(self, text: str) -> str:
        """
        Extract the type of question based on question word.
        
        Args:
            text: Question text
            
        Returns:
            Question type (what, how, when, etc.)
        """
        if not text:
            return "unknown"
        
        text = text.lower().strip()
        
        # Question word mapping
        question_patterns = {
            'what': ['what', 'what\'s', 'whats'],
            'how': ['how', 'how\'s', 'hows'],
            'when': ['when', 'when\'s', 'whens'],
            'where': ['where', 'where\'s', 'wheres'],
            'who': ['who', 'who\'s', 'whos'],
            'why': ['why', 'why\'s', 'whys'],
            'which': ['which'],
            'is': ['is', 'are', 'am'],
            'can': ['can', 'could'],
            'does': ['does', 'do', 'did'],
            'will': ['will', 'would'],
        }
        
        words = text.split()
        if not words:
            return "unknown"
        
        first_word = words[0]
        
        for q_type, patterns in question_patterns.items():
            if first_word in patterns:
                return q_type
        
        return "unknown"
    
    def normalize_attribute_name(self, attr_name: str) -> str:
        """
        Normalize attribute name for matching.
        
        Args:
            attr_name: Attribute name
            
        Returns:
            Normalized attribute name
        """
        if not attr_name:
            return ""
        
        # Convert to lowercase
        normalized = attr_name.lower().strip()
        
        # Replace common separators with space
        normalized = re.sub(r'[_\-/]', ' ', normalized)
        
        # Remove extra whitespace
        normalized = re.sub(r'\s+', ' ', normalized)
        
        return normalized.strip()
    
    def is_complete_sentence(self, text: str) -> bool:
        """
        Check if text is a complete sentence.
        
        Args:
            text: Input text
            
        Returns:
            True if text appears to be a complete sentence
        """
        if not text:
            return False
        
        text = text.strip()
        
        # Should have minimum length
        if len(text) < 10:
            return False
        
        # Should start with capital letter
        if not text[0].isupper():
            return False
        
        # Should end with proper punctuation
        if not text[-1] in '.!?':
            return False
        
        # Should have a verb (basic check)
        blob = TextBlob(text)
        try:
            has_verb = any(tag.startswith('VB') for word, tag in blob.tags)
            return has_verb
        except:
            return True
    
    def capitalize_sentence(self, text: str) -> str:
        """
        Properly capitalize a sentence.
        
        Args:
            text: Input text
            
        Returns:
            Capitalized text
        """
        if not text:
            return ""
        
        text = text.strip()
        
        # Capitalize first letter
        if text:
            text = text[0].upper() + text[1:]
        
        # Ensure proper ending punctuation
        if text and text[-1] not in '.!?':
            text += '.'
        
        return text
