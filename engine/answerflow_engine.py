"""
AnswerFlow AI Engine - Main Orchestrator
Coordinates all modules to process questions and generate human-like answers
"""

import os
import json
import yaml
from typing import Dict, List, Optional
import logging

from .question_classifier import QuestionClassifier
from .attribute_matcher import AttributeMatcher
from .answer_generator import AnswerGenerator
from .answer_validator import AnswerValidator

logger = logging.getLogger(__name__)


class AnswerFlowEngine:
    """
    Main AnswerFlow AI engine that orchestrates the complete pipeline:
    1. Question Classification (ML)
    2. Attribute Matching (NLP/Semantic Similarity)
    3. Answer Generation (Template-based + NLP)
    4. Answer Validation (Business Rules)
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize AnswerFlow AI engine.
        
        Args:
            config_path: Path to configuration YAML file
        """
        logger.info("Initializing AnswerFlow AI Engine...")
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize components
        self._initialize_components()
        
        # Statistics
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'fallback': 0,
            'by_question_type': {},
            'by_method': {}
        }
        
        logger.info("AnswerFlow AI Engine initialized successfully")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        try:
            if os.path.exists(config_path):
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f)
                logger.info(f"Loaded configuration from {config_path}")
                return config
            else:
                logger.warning(f"Config file not found: {config_path}. Using defaults.")
                return self._get_default_config()
        except Exception as e:
            logger.error(f"Failed to load config: {e}. Using defaults.")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Get default configuration."""
        return {
            'model': {
                'question_classifier': {
                    'model_name': 'distilbert-base-uncased',
                    'confidence_threshold': 0.75
                },
                'similarity': {
                    'model_name': 'sentence-transformers/all-MiniLM-L6-v2',
                    'similarity_threshold': 0.65
                }
            },
            'validation': {
                'min_sentence_length': 10,
                'max_sentence_length': 300,
                'require_complete_sentence': True
            },
            'fallback': {
                'message': 'Needs BUs Intervention',
                'min_attribute_relevance': 0.5
            }
        }
    
    def _initialize_components(self):
        """Initialize all engine components."""
        logger.info("Initializing components...")
        
        # Get configuration
        classifier_config = self.config.get('model', {}).get('question_classifier', {})
        similarity_config = self.config.get('model', {}).get('similarity', {})
        model_paths = self.config.get('model', {}).get('paths', {})
        
        # Initialize Question Classifier
        self.classifier = QuestionClassifier(
            model_name=classifier_config.get('model_name', 'distilbert-base-uncased'),
            confidence_threshold=classifier_config.get('confidence_threshold', 0.75)
        )
        
        # Try to load trained model if available
        classifier_model_path = model_paths.get('classifier_model')
        if classifier_model_path and os.path.exists(classifier_model_path):
            self.classifier.load_model(classifier_model_path)
        
        # Initialize Attribute Matcher
        self.matcher = AttributeMatcher(
            model_name=similarity_config.get('model_name', 'sentence-transformers/all-MiniLM-L6-v2'),
            similarity_threshold=similarity_config.get('similarity_threshold', 0.65)
        )
        
        # Initialize Answer Generator
        templates_path = model_paths.get('templates', 'data/templates/answer_templates.json')
        if not os.path.isabs(templates_path):
            # Make path relative to engine directory
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            templates_path = os.path.join(base_dir, templates_path)
        
        self.generator = AnswerGenerator(templates_path=templates_path)
        
        # Initialize Answer Validator
        self.validator = AnswerValidator(config=self.config)
        
        logger.info("All components initialized")
    
    def process_question(self, question: str, 
                        product_attributes: Dict[str, str],
                        return_details: bool = False) -> str:
        """
        Process a single question and generate an answer.
        
        Args:
            question: Customer question text
            product_attributes: Dict of product attribute name -> value
            return_details: If True, return detailed processing info
            
        Returns:
            Generated answer (str) or detailed result (dict)
        """
        logger.info(f"Processing question: {question[:100]}...")
        
        # Update stats
        self.stats['total_processed'] += 1
        
        # Step 1: Classify question
        classification = self.classifier.classify(question)
        question_type = classification['question_type']
        
        logger.debug(f"Question classified as: {question_type} (confidence: {classification['confidence']:.2f})")
        
        # Track stats
        self.stats['by_question_type'][question_type] = \
            self.stats['by_question_type'].get(question_type, 0) + 1
        
        # Step 2: Find relevant attributes
        relevant_attributes = self.matcher.find_relevant_attributes(
            question, 
            product_attributes,
            top_k=5
        )
        
        logger.debug(f"Found {len(relevant_attributes)} relevant attributes")
        
        # Step 3: Generate answer
        answer_result = self.generator.generate_answer(
            question=question,
            question_type=question_type,
            relevant_attributes=relevant_attributes,
            product_attributes=product_attributes
        )
        
        answer = answer_result['answer']
        confidence = answer_result['confidence']
        
        logger.debug(f"Generated answer: {answer[:100]}...")
        
        # Step 4: Validate answer
        validation = self.validator.validate(answer, question)
        
        # Check if fallback is needed
        use_fallback = self.validator.should_use_fallback(
            answer, 
            confidence,
            min_confidence=self.config.get('fallback', {}).get('min_attribute_relevance', 0.5)
        )
        
        if use_fallback or not validation['is_valid']:
            # Use fallback message
            answer = self.validator.get_fallback_message(question_type)
            logger.info(f"Using fallback: {validation.get('reason', 'Low confidence')}")
            self.stats['fallback'] += 1
        else:
            self.stats['successful'] += 1
        
        # Track method stats
        method = answer_result.get('method', 'unknown')
        self.stats['by_method'][method] = self.stats['by_method'].get(method, 0) + 1
        
        # Return result
        if return_details:
            return {
                'answer': answer,
                'question_type': question_type,
                'classification_confidence': classification['confidence'],
                'classification_method': classification['method'],
                'num_relevant_attributes': len(relevant_attributes),
                'answer_confidence': confidence,
                'answer_method': answer_result['method'],
                'validation_passed': validation['is_valid'],
                'used_fallback': use_fallback,
                'relevant_attributes': [
                    {'name': name, 'value': value, 'score': score}
                    for name, value, score in relevant_attributes
                ]
            }
        else:
            return answer
    
    def process_batch(self, questions_data: List[Dict]) -> List[Dict]:
        """
        Process multiple questions in batch.
        
        Args:
            questions_data: List of dicts with 'question' and 'product_attributes'
            
        Returns:
            List of result dicts
        """
        logger.info(f"Processing batch of {len(questions_data)} questions...")
        
        results = []
        for i, item in enumerate(questions_data):
            question = item.get('question', '')
            product_attributes = item.get('product_attributes', {})
            
            result = self.process_question(
                question, 
                product_attributes,
                return_details=True
            )
            
            # Add original data
            result['question'] = question
            result['question_id'] = item.get('question_id', i)
            
            results.append(result)
            
            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(questions_data)} questions")
        
        logger.info(f"Batch processing complete: {len(results)} results")
        return results
    
    def get_statistics(self) -> Dict:
        """
        Get processing statistics.
        
        Returns:
            Dict with statistics
        """
        stats = self.stats.copy()
        
        # Calculate percentages
        if stats['total_processed'] > 0:
            stats['success_rate'] = stats['successful'] / stats['total_processed']
            stats['fallback_rate'] = stats['fallback'] / stats['total_processed']
        else:
            stats['success_rate'] = 0.0
            stats['fallback_rate'] = 0.0
        
        return stats
    
    def reset_statistics(self):
        """Reset processing statistics."""
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'fallback': 0,
            'by_question_type': {},
            'by_method': {}
        }
        logger.info("Statistics reset")
