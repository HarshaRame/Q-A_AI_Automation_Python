# Models Directory

This directory stores trained ML models:

- `question_classifier.pt` - Fine-tuned question classifier model
- `similarity_model/` - Sentence transformer model cache

Models will be downloaded automatically on first run.

## Model Files

The following models are used by AnswerFlow AI:

1. **Question Classifier** (Optional - uses rule-based if not available)
   - Base model: `distilbert-base-uncased`
   - Can be fine-tuned on JCPenney Q&A data
   
2. **Similarity Model** (Downloaded automatically)
   - Model: `sentence-transformers/all-MiniLM-L6-v2`
   - Size: ~80MB
   - Cached in: `~/.cache/huggingface/`

## Training Your Own Model

To train a custom question classifier:

```bash
# (Future feature - training module)
python training/train_classifier.py --data training_data.csv --epochs 50
```

This will save the trained model to this directory.
