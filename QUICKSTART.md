# AnswerFlow AI - Quick Start Guide

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- **torch** - PyTorch for deep learning
- **transformers** - HuggingFace transformers for question classification
- **sentence-transformers** - For semantic similarity matching
- **scikit-learn** - Machine learning utilities
- **textblob** - Natural language processing
- **nltk** - NLP toolkit
- **rich** - Beautiful terminal output

### 2. Download NLTK Data

The first time you run the engine, it will automatically download required NLTK data (punkt tokenizer, stopwords).

## Basic Usage

### Option 1: Complete Pipeline with File Dialog (Recommended)

Simply run the main script and select your CSV file:

```bash
python main.py
```

This will:
- Open Windows file dialog to select CSV or JSON file
- Automatically detect file type
- Run preprocessor if CSV (fetches product data from API)
- Process with AI engine
- Generate results JSON file

### Option 2: Command Line with CSV File

```bash
python main.py path/to/questions.csv
```

This will:
- Automatically run the preprocessor on the CSV
- Fetch product data via API
- Process questions with ML/NLP engine
- Save results to `*_ai_answers.json`

### Option 3: Command Line with Preprocessed JSON

If you already have preprocessed JSON from the AnswerFlow preprocessor:

```bash
python main.py preprocessed_data.json
```

### Option 4: Two-Step Process (Manual)

**Step 1: Run Preprocessor**
```bash
cd ../AnswerFlow
python answerflow_preprocessor.py
```
This generates `answerflow_input_for_chatgpt.json`

**Step 2: Run AI Engine**
```bash
cd ../AnswerFlow_AI
python main.py ../AnswerFlow/answerflow_input_for_chatgpt.json --no-preprocess
```

### Option 5: Use AI Engine Directly

```python
from engine.answerflow_engine import AnswerFlowEngine

# Initialize
engine = AnswerFlowEngine(config_path="config.yaml")

# Process a question
question = "What is this made of?"
product_attributes = {
    'Fiber Content': '100% Polyester',
    'Material': 'Polyester'
}

answer = engine.process_question(question, product_attributes)
print(answer)
# Output: "This item is made from 100% polyester."
```

### Option 3: Run Examples

```bash
python example_usage.py
```

This demonstrates:
- Single question processing
- Detailed processing with metadata
- Batch processing
- Statistics tracking

## How It Works

### 1. Question Classification (ML)
Uses **DistilBERT** transformer model to classify questions into categories:
- SIZE_DIMENSION
- MATERIAL_COMPOSITION
- CARE_INSTRUCTIONS
- COMPATIBILITY
- COLOR_STYLE
- WARRANTY_RETURN
- GENERAL

### 2. Attribute Matching (Semantic Similarity)
Uses **Sentence-BERT** (all-MiniLM-L6-v2) to:
- Encode question as vector embedding
- Encode product attributes as vector embeddings
- Calculate cosine similarity
- Find most relevant attributes

### 3. Answer Generation (Template + NLP)
- Selects appropriate template based on question type
- Fills template with attribute values
- Uses **TextBlob** for natural language processing
- Ensures grammatical correctness

### 4. Answer Validation (Business Rules)
Validates answers against strict rules:
- ✓ Complete sentences only
- ✓ Proper capitalization and punctuation
- ✓ No raw data dumps (e.g., "100% Polyester, 10 inches")
- ✓ No forbidden phrases
- ✓ Minimum quality standards
- ✗ Falls back to "Needs BUs Intervention" if validation fails

## Configuration

Edit `config.yaml` to customize:

```yaml
model:
  question_classifier:
    model_name: "distilbert-base-uncased"
    confidence_threshold: 0.75
  
  similarity:
    model_name: "sentence-transformers/all-MiniLM-L6-v2"
    similarity_threshold: 0.65

validation:
  min_sentence_length: 10
  max_sentence_length: 300
  require_complete_sentence: true

fallback:
  message: "Needs BUs Intervention"
  min_attribute_relevance: 0.5
```

## Command Line Options

```bash
# Use file dialog (no arguments)
python main.py

# Direct CSV input (runs preprocessor automatically)
python main.py questions.csv

# Direct JSON input (skips preprocessing)
python main.py preprocessed.json

# Specify output file
python main.py input.csv -o custom_output.json

# Use custom config
python main.py input.csv -c custom_config.yaml

# Skip statistics display
python main.py input.csv --no-stats

# Skip preprocessing (JSON input only)
python main.py preprocessed.json --no-preprocess
```

## Output Format

The system generates **two output files**:

### 1. CSV File (Main Output)
**Filename:** `Processed_AI_Answers.csv`

Compatible with existing workflow. Contains:
```
product_id,product_name,brand_name,question_id,question_text,answer
```

Example:
```csv
product_id,product_name,brand_name,question_id,question_text,answer
PP12345,Cotton T-Shirt,JCPenney,Q001,What is this made of?,"This item is made from 100% cotton for comfort and breathability."
PP12345,Cotton T-Shirt,JCPenney,Q002,How do I wash this?,"This item is machine washable. Tumble dry on low heat for best results."
```

### 2. Detailed JSON File
**Filename:** `Processed_AI_Answers_detailed.json`

Contains full processing metadata:
```json
{
  "metadata": {
    "generated_at": "2025-11-24T...",
    "total_questions": 100,
    "engine": "AnswerFlow AI",
    "version": "1.0.0"
  },
  "results": [
    {
      "question_id": "Q123",
      "product_id": "P456",
      "question": "What is this made of?",
      "answer": "This item is made from 100% polyester.",
      "question_type": "MATERIAL_COMPOSITION",
      "classification_confidence": 0.95,
      "answer_confidence": 0.88,
      "validation_passed": true,
      "used_fallback": false,
      "relevant_attributes": [...]
    }
  ]
}
```

## Advantages Over ChatGPT

1. **Deterministic**: Same input always produces same output
2. **Rule-Compliant**: Hard-coded validation ensures business rules are never violated
3. **Cost-Free**: No API fees after initial setup
4. **Fast**: Processes questions in milliseconds
5. **Transparent**: Full visibility into classification, matching, and generation logic
6. **Offline**: Works without internet connection (after models downloaded)
7. **Customizable**: Easy to add new rules, templates, and question types

## Troubleshooting

### GPU Support
If you have CUDA-capable GPU:
```bash
# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

The engine will automatically use GPU if available.

### Memory Issues
If you encounter memory errors:
1. Reduce batch size in `config.yaml`
2. Use CPU instead of GPU
3. Process questions in smaller batches

### Model Download
First run downloads models (~100MB):
- DistilBERT: ~250MB
- Sentence-BERT: ~80MB

These are cached in `~/.cache/huggingface/`

## Integration with Existing Workflow

Replace the ChatGPT step in your current workflow:

**Before:**
```
Preprocessor → ChatGPT API → Results
```

**After:**
```
Preprocessor → AnswerFlow AI → Results
```

The preprocessor remains unchanged. The AI engine reads the same JSON format and produces compatible output.

## Support

For issues or questions, contact the AUTO-1434 team.
