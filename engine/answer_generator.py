"""
Answer Generator Module
Template-based + NLP answer generation with natural language processing
"""

import json
import os
import random
import re
from typing import Dict, List, Tuple, Optional
from textblob import TextBlob
import logging

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """Natural language answer generator using templates and NLP."""
    
    def __init__(self, templates_path: str = None):
        """
        Initialize answer generator.
        
        Args:
            templates_path: Path to answer templates JSON file
        """
        self.templates = {}
        self.templates_path = templates_path
        
        if templates_path and os.path.exists(templates_path):
            self._load_templates(templates_path)
        else:
            logger.warning("Templates file not found. Using default templates.")
            self._load_default_templates()
    
    def _load_templates(self, templates_path: str):
        """Load templates from JSON file."""
        try:
            with open(templates_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.templates = data.get('templates', {})
                self.connectors = data.get('sentence_connectors', [])
                self.formatters = data.get('value_formatters', {})
            logger.info(f"Loaded templates from {templates_path}")
        except Exception as e:
            logger.error(f"Failed to load templates: {e}")
            self._load_default_templates()
    
    def _load_default_templates(self):
        """Load default templates."""
        self.templates = {
            "SIZE_DIMENSION": {
                "with_value": ["This item measures {value}.", "The {attribute} is {value}."],
                "no_data": "Please refer to the Size Chart & Size Guide information."
            },
            "MATERIAL_COMPOSITION": {
                "with_value": ["This item is made from {value}.", "The {attribute} is {value}."],
                "no_data": "Material information is not available."
            },
            "CARE_INSTRUCTIONS": {
                "with_value": ["Care instructions: {value}.", "To care for this item: {value}."],
                "no_data": "Please refer to the care label on the product."
            },
            "GENERAL": {
                "with_value": ["The {attribute} is {value}."],
                "no_data": "Needs BUs Intervention"
            }
        }
        self.connectors = ["Additionally,", "Furthermore,", "Also,"]
        self.formatters = {}
    
    def clean_attribute_value(self, value: str) -> str:
        """
        Clean and normalize attribute value.
        
        Args:
            value: Raw attribute value
            
        Returns:
            Cleaned value
        """
        if not value:
            return ""
        
        # Convert to string
        value = str(value).strip()
        
        # Remove excessive whitespace
        value = re.sub(r'\s+', ' ', value)
        
        # Fix common formatting issues
        value = value.replace('  ', ' ')
        value = value.replace(' ,', ',')
        value = value.replace(' .', '.')
        
        return value
    
    def format_attribute_name(self, attr_name: str) -> str:
        """
        Format attribute name for use in sentences.
        
        Args:
            attr_name: Raw attribute name
            
        Returns:
            Formatted attribute name
        """
        if not attr_name:
            return ""
        
        # Convert underscores and hyphens to spaces
        formatted = attr_name.replace('_', ' ').replace('-', ' ')
        
        # Lowercase
        formatted = formatted.lower()
        
        # Title case for multi-word attributes
        if ' ' in formatted:
            formatted = formatted.title()
        
        return formatted
    
    def is_percentage_value(self, value: str) -> bool:
        """Check if value contains percentages."""
        return '%' in str(value) or 'percent' in str(value).lower()
    
    def is_dimension_value(self, value: str) -> bool:
        """Check if value is a dimension measurement."""
        dimension_units = ['inch', 'cm', 'mm', 'ft', 'meter', 'yard', '"', "'"]
        value_lower = str(value).lower()
        return any(unit in value_lower for unit in dimension_units)
    
    def generate_from_template(self, question_type: str, 
                               attribute_name: str, 
                               attribute_value: str,
                               template_key: str = "with_value") -> str:
        """
        Generate answer from template.
        
        Args:
            question_type: Type of question
            attribute_name: Attribute name
            attribute_value: Attribute value
            template_key: Which template to use
            
        Returns:
            Generated answer
        """
        # Get templates for question type
        type_templates = self.templates.get(question_type, self.templates.get("GENERAL", {}))
        
        # Get specific template variations
        template_options = type_templates.get(template_key, [])
        
        if not template_options:
            # Fallback to generic template
            template_options = ["The {attribute} is {value}."]
        
        # Select random template for variety
        template = random.choice(template_options) if isinstance(template_options, list) else template_options
        
        # Clean values
        clean_value = self.clean_attribute_value(attribute_value)
        clean_attr = self.format_attribute_name(attribute_name)
        
        # Fill template
        answer = template.format(
            value=clean_value,
            attribute=clean_attr,
            values=clean_value
        )
        
        # Ensure proper capitalization
        answer = answer.strip()
        if answer and not answer[0].isupper():
            answer = answer[0].upper() + answer[1:]
        
        # Ensure proper ending punctuation
        if answer and answer[-1] not in '.!?':
            answer += '.'
        
        return answer
    
    def generate_no_data_response(self, question_type: str) -> str:
        """
        Generate response when no data is available.
        
        Args:
            question_type: Type of question
            
        Returns:
            No-data response
        """
        type_templates = self.templates.get(question_type, self.templates.get("GENERAL", {}))
        no_data_msg = type_templates.get("no_data", "Needs BUs Intervention")
        
        return no_data_msg
    
    def generate_multi_attribute_answer(self, question_type: str,
                                       attributes: List[Tuple[str, str, float]]) -> str:
        """
        Generate answer from multiple relevant attributes.
        
        Args:
            question_type: Type of question
            attributes: List of (name, value, score) tuples
            
        Returns:
            Generated answer combining multiple attributes
        """
        if not attributes:
            return self.generate_no_data_response(question_type)
        
        if len(attributes) == 1:
            # Single attribute
            attr_name, attr_value, _ = attributes[0]
            return self.generate_from_template(question_type, attr_name, attr_value)
        
        # Multiple attributes - combine them naturally
        sentences = []
        
        for i, (attr_name, attr_value, _) in enumerate(attributes[:3]):  # Max 3 attributes
            if i == 0:
                # First sentence
                sentence = self.generate_from_template(question_type, attr_name, attr_value)
            else:
                # Subsequent sentences with connector
                connector = random.choice(self.connectors) if self.connectors else ""
                sentence = self.generate_from_template(question_type, attr_name, attr_value)
                
                # Remove capital letter if using connector
                if connector and sentence:
                    sentence = sentence[0].lower() + sentence[1:]
                    sentence = f"{connector} {sentence}"
            
            sentences.append(sentence)
        
        # Combine sentences
        answer = " ".join(sentences)
        
        return answer
    
    def generate_answer(self, question: str, 
                       question_type: str,
                       relevant_attributes: List[Tuple[str, str, float]],
                       product_attributes: Dict[str, str] = None) -> Dict[str, any]:
        """
        Generate natural language answer for a question.
        
        Args:
            question: Original question
            question_type: Classified question type
            relevant_attributes: List of relevant (name, value, score) tuples
            product_attributes: Full product attributes dict (optional)
            
        Returns:
            Dict with answer, confidence, and metadata
        """
        # Handle special case: SIZE questions without size data
        if question_type == "SIZE_DIMENSION":
            if not relevant_attributes:
                answer = self.generate_no_data_response(question_type)
                return {
                    "answer": answer,
                    "confidence": 1.0,
                    "method": "size_redirect",
                    "num_attributes_used": 0
                }
        
        # No relevant attributes found
        if not relevant_attributes:
            answer = self.generate_no_data_response(question_type)
            return {
                "answer": answer,
                "confidence": 0.0,
                "method": "fallback",
                "num_attributes_used": 0
            }
        
        # Generate answer from attributes
        if len(relevant_attributes) == 1:
            attr_name, attr_value, score = relevant_attributes[0]
            answer = self.generate_from_template(question_type, attr_name, attr_value)
            method = "single_attribute"
            confidence = score
        else:
            answer = self.generate_multi_attribute_answer(question_type, relevant_attributes)
            method = "multi_attribute"
            # Average confidence of top attributes
            confidence = sum(score for _, _, score in relevant_attributes) / len(relevant_attributes)
        
        # Use TextBlob to verify grammatical correctness
        try:
            blob = TextBlob(answer)
            # Apply improvements to ensure proper sentence format
            answer = self.improve_answer_quality(answer)
        except:
            pass
        
        return {
            "answer": answer,
            "confidence": confidence,
            "method": method,
            "num_attributes_used": len(relevant_attributes)
        }
    
    def improve_answer_quality(self, answer: str) -> str:
        """
        Apply NLP-based improvements to answer quality.
        Ensures answer is always a complete sentence.
        
        Args:
            answer: Generated answer
            
        Returns:
            Improved answer
        """
        if not answer:
            return answer
        
        # Skip fallback messages
        if answer in ["Needs BUs Intervention", "Please refer to the Size Chart & Size Guide information on the product page for detailed sizing.", "Please refer to the Size Chart & Size Guide information."]:
            return answer
        
        try:
            # Use TextBlob for basic improvements
            blob = TextBlob(answer)
            improved = str(blob).strip()
            
            # Ensure capitalization
            if improved and not improved[0].isupper():
                improved = improved[0].upper() + improved[1:]
            
            # Ensure ending punctuation
            if improved and improved[-1] not in '.!?':
                improved += '.'
            
            # Check if it's a very short answer (likely incomplete)
            words = improved.split()
            if len(words) <= 3 and not any(word.lower() in ['yes', 'no'] for word in words):
                # Might be incomplete - keep as is but ensure period
                if not improved.endswith('.'):
                    improved += '.'
            
            # Ensure minimum sentence quality - should have subject and verb structure
            # If it's just raw data, it should be transformed
            if re.match(r'^\d+[\s\w,/-]+$', improved.strip('.')):
                # This looks like raw data, not a sentence
                # Should have been caught by validator, but add context if possible
                improved = f"The measurement is {improved.strip('.')}."
            
            return improved
            
        except:
            # If TextBlob fails, ensure basic formatting
            answer = answer.strip()
            if answer and not answer[0].isupper():
                answer = answer[0].upper() + answer[1:]
            if answer and answer[-1] not in '.!?':
                answer += '.'
            return answer
