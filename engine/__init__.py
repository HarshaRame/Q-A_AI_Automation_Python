"""
AnswerFlow AI Engine Package
Custom NLP/ML solution for automated customer question answering
"""

__version__ = "1.0.0"
__author__ = "JCPenney/Catalyst Brands - AUTO-1434 Team"

from .answerflow_engine import AnswerFlowEngine
from .question_classifier import QuestionClassifier
from .attribute_matcher import AttributeMatcher
from .answer_generator import AnswerGenerator
from .answer_validator import AnswerValidator

__all__ = [
    'AnswerFlowEngine',
    'QuestionClassifier',
    'AttributeMatcher',
    'AnswerGenerator',
    'AnswerValidator'
]

__all__ = ['AnswerFlowEngine']
