# AnswerFlow AI - Custom NLP/ML Question Answering Engine

## Project Overview

A custom Natural Language Processing and Machine Learning solution for automatically answering customer questions on JCPenney product pages. This system replaces the ChatGPT-based approach with a deterministic, rule-based + ML hybrid engine that ensures strict compliance with business rules.

## Key Advantages Over ChatGPT

1. **Strict Rule Enforcement**: Hard-coded validation rules that are never violated
2. **Deterministic Outputs**: Same input always produces same output
3. **Cost Effective**: No per-query API fees
4. **Domain-Specific**: Trained specifically on eCommerce product Q&A data
5. **Transparent & Auditable**: Full visibility into decision-making logic

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    AnswerFlow AI Engine                     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. Question Classifier (ML)                                │
│     ├── Size/Dimension Questions                            │
│     ├── Material/Composition Questions                      │
│     ├── Care Instructions Questions                         │
│     ├── Compatibility Questions                             │
│     └── General Product Questions                           │
│                                                             │
│  2. Attribute Matcher (NLP)                                 │
│     ├── Semantic Similarity Matching                        │
│     ├── Keyword Extraction & Matching                       │
│     └── Relevance Scoring                                   │
│                                                             │
│  3. Answer Generator (Template-based + ML)                  │
│     ├── Template Selection                                  │
│     ├── Natural Language Generation                         │
│     └── Sentence Construction                               │
│                                                             │
│  4. Answer Validator (Hard Rules)                           │
│     ├── Sentence Structure Validation                       │
│     ├── Relevance Check                                     │
│     ├── Raw Data Dump Detection                             │
│     └── Generic Answer Detection                            │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Project Structure

```
AnswerFlow_AI/
├── README.md
├── requirements.txt
├── config.yaml
├── main.py                          # Main entry point
├── engine/
│   ├── __init__.py
│   ├── answerflow_engine.py         # Core orchestrator
│   ├── question_classifier.py       # ML-based question classification
│   ├── attribute_matcher.py         # NLP attribute matching
│   ├── answer_generator.py          # Template-based answer generation
│   └── answer_validator.py          # Validation rules engine
├── models/
│   ├── __init__.py
│   ├── question_classifier_model.py # Question type classifier
│   ├── similarity_model.py          # Semantic similarity
│   └── templates.py                 # Answer templates
├── rules/
│   ├── __init__.py
│   ├── size_rules.py                # Size-specific rules
│   ├── care_rules.py                # Care instruction rules
│   ├── material_rules.py            # Material/composition rules
│   └── fallback_rules.py            # Fallback decision rules
├── training/
│   ├── __init__.py
│   ├── train_classifier.py          # Train question classifier
│   ├── prepare_training_data.py     # Data preparation
│   └── evaluate_model.py            # Model evaluation
├── utils/
│   ├── __init__.py
│   ├── text_processor.py            # Text preprocessing utilities
│   ├── logger.py                    # Logging configuration
│   └── metrics.py                   # Performance metrics
├── data/
│   ├── training_data/               # Training datasets
│   ├── templates/                   # Answer templates
│   └── models/                      # Saved models
└── tests/
    ├── __init__.py
    ├── test_classifier.py
    ├── test_matcher.py
    ├── test_generator.py
    └── test_validator.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from engine.answerflow_engine import AnswerFlowEngine

# Initialize engine
engine = AnswerFlowEngine()

# Process question
question = "What is the material of this product?"
product_data = {
    'product_attributes': {
        'Fiber Content': '100% Polyester',
        'Material': 'Polyester'
    }
}

answer = engine.process_question(question, product_data)
print(answer)
# Output: "This item is made from 100% polyester for easy care and durability."
```

## Training the Model

```bash
# Prepare training data
python training/prepare_training_data.py --input data/historical_qa.csv

# Train classifier
python training/train_classifier.py --epochs 50

# Evaluate model
python training/evaluate_model.py --test-data data/test_set.csv
```

## Features

### 1. Question Classification
- Uses transformer-based models (BERT/DistilBERT) for question type classification
- Classifies into predefined categories with confidence scores
- Falls back to rule-based classification for edge cases

### 2. Intelligent Attribute Matching
- Semantic similarity using sentence transformers
- Keyword-based matching with fuzzy search
- Relevance scoring to determine if attributes can answer question

### 3. Natural Answer Generation
- Template-based generation ensures grammatically correct sentences
- Context-aware template selection
- No raw data dumps - all answers are complete sentences

### 4. Strict Validation
- **Sentence Structure**: Validates complete grammatical sentences
- **Relevance Check**: Ensures answer addresses the question
- **Raw Data Detection**: Blocks outputs like "100% Polyester, 10 Inches"
- **Generic Answer Detection**: Prevents meaningless responses
- **Fallback Enforcement**: Automatically uses "Needs BUs Intervention" when needed

## Business Rules Implementation

### Size Questions
```python
if question_type == "SIZE" and not has_size_data(product_attributes):
    return "Please refer to the Size Chart & Size Guide information"
```

### Missing Data
```python
if not has_relevant_attributes(question, product_attributes):
    return "Needs BUs Intervention"
```

### Raw Data Prevention
```python
if is_raw_data_dump(answer):
    return "Needs BUs Intervention"
```

## Performance Metrics

- **Classification Accuracy**: Target >95%
- **Relevance Precision**: Target >90%
- **Answer Quality Score**: Target >85%
- **Fallback Rate**: Target <15%

## Development Roadmap

### Phase 1 (Weeks 1-2): Foundation
- [x] Project structure setup
- [ ] Rule-based question classifier
- [ ] Template-based answer generator
- [ ] Validation engine

### Phase 2 (Weeks 3-4): ML Integration
- [ ] Train question classifier model
- [ ] Implement semantic similarity matcher
- [ ] Fine-tune on JCPenney data

### Phase 3 (Weeks 5-6): Optimization
- [ ] Model performance tuning
- [ ] Template expansion
- [ ] A/B testing vs ChatGPT

### Phase 4 (Ongoing): Continuous Learning
- [ ] Logging and monitoring
- [ ] Feedback loop integration
- [ ] Automated retraining pipeline

## Configuration

See `config.yaml` for system configuration options:
- Model parameters
- Answer templates
- Validation rules
- Fallback thresholds

## Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific test
python -m pytest tests/test_classifier.py

# Run with coverage
python -m pytest --cov=engine tests/
```

## License

Internal JCPenney/Catalyst Brands project

## Contributors

- Development Team: AUTO-1434
- Project: AnswerFlow AI Engine
