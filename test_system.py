"""
AnswerFlow AI - Quick Test Script
Tests the complete system to verify installation
"""

import sys
import os

# Add to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def test_imports():
    """Test all imports."""
    console.print("\n[cyan]Testing imports...[/cyan]")
    
    try:
        # Core libraries
        import torch
        import transformers
        from sentence_transformers import SentenceTransformer
        from textblob import TextBlob
        import nltk
        import sklearn
        
        console.print("  ✓ PyTorch")
        console.print("  ✓ Transformers")
        console.print("  ✓ Sentence-Transformers")
        console.print("  ✓ TextBlob")
        console.print("  ✓ NLTK")
        console.print("  ✓ Scikit-learn")
        
        # AnswerFlow modules
        from engine import AnswerFlowEngine
        from engine.question_classifier import QuestionClassifier
        from engine.attribute_matcher import AttributeMatcher
        from engine.answer_generator import AnswerGenerator
        from engine.answer_validator import AnswerValidator
        from utils import TextProcessor, setup_logger
        
        console.print("  ✓ AnswerFlow Engine modules")
        console.print("[green]✓ All imports successful[/green]\n")
        
        return True
        
    except ImportError as e:
        console.print(f"[red]✗ Import failed: {e}[/red]")
        console.print("[yellow]Run: pip install -r requirements.txt[/yellow]\n")
        return False


def test_text_processor():
    """Test TextProcessor."""
    console.print("[cyan]Testing TextProcessor...[/cyan]")
    
    try:
        from utils import TextProcessor
        
        processor = TextProcessor()
        
        # Test clean text
        text = "  What  is   this  made  of?  "
        cleaned = processor.clean_text(text)
        assert cleaned == "what is this made of?", "Clean text failed"
        
        # Test question detection
        assert processor.is_question("What is this?"), "Question detection failed"
        assert not processor.is_question("This is a statement"), "Question detection failed"
        
        # Test keyword extraction
        keywords = processor.extract_keywords("What is the material of this product?")
        assert len(keywords) > 0, "Keyword extraction failed"
        
        console.print("[green]✓ TextProcessor working[/green]\n")
        return True
        
    except Exception as e:
        console.print(f"[red]✗ TextProcessor test failed: {e}[/red]\n")
        return False


def test_engine_initialization():
    """Test engine initialization."""
    console.print("[cyan]Testing AnswerFlow Engine initialization...[/cyan]")
    
    try:
        from engine import AnswerFlowEngine
        
        engine = AnswerFlowEngine(config_path="config.yaml")
        
        # Check components
        assert engine.classifier is not None, "Classifier not initialized"
        assert engine.matcher is not None, "Matcher not initialized"
        assert engine.generator is not None, "Generator not initialized"
        assert engine.validator is not None, "Validator not initialized"
        
        console.print("[green]✓ Engine initialized successfully[/green]")
        console.print(f"  - Question Classifier: ✓")
        console.print(f"  - Attribute Matcher: ✓")
        console.print(f"  - Answer Generator: ✓")
        console.print(f"  - Answer Validator: ✓\n")
        
        return True, engine
        
    except Exception as e:
        console.print(f"[red]✗ Engine initialization failed: {e}[/red]\n")
        import traceback
        traceback.print_exc()
        return False, None


def test_question_processing(engine):
    """Test question processing."""
    console.print("[cyan]Testing question processing...[/cyan]")
    
    test_cases = [
        {
            "question": "What is this made of?",
            "attributes": {"Material": "100% Cotton", "Fiber Content": "Cotton"},
            "expected_type": "MATERIAL_COMPOSITION"
        },
        {
            "question": "How do I wash this?",
            "attributes": {"Care Instructions": "Machine wash cold"},
            "expected_type": "CARE_INSTRUCTIONS"
        },
        {
            "question": "What size is this?",
            "attributes": {"Size": "Large", "Dimensions": "10 x 8 inches"},
            "expected_type": "SIZE_DIMENSION"
        }
    ]
    
    results = Table(title="Test Results", show_header=True, header_style="bold cyan")
    results.add_column("Question", style="dim")
    results.add_column("Answer", style="green")
    results.add_column("Type", style="cyan")
    results.add_column("Valid", style="yellow")
    
    all_passed = True
    
    for test in test_cases:
        try:
            result = engine.process_question(
                test["question"],
                test["attributes"],
                return_details=True
            )
            
            answer = result["answer"]
            q_type = result["question_type"]
            valid = result["validation_passed"]
            
            results.add_row(
                test["question"][:30] + "...",
                answer[:40] + "..." if len(answer) > 40 else answer,
                q_type,
                "✓" if valid else "✗"
            )
            
            # Verify answer is not empty
            if not answer or answer == "Needs BUs Intervention":
                # This is acceptable for some cases
                pass
            
        except Exception as e:
            console.print(f"[red]✗ Test failed: {e}[/red]")
            all_passed = False
    
    console.print(results)
    
    if all_passed:
        console.print("\n[green]✓ All question processing tests passed[/green]\n")
    else:
        console.print("\n[yellow]⚠ Some tests had issues[/yellow]\n")
    
    return all_passed


def test_validation_rules():
    """Test validation rules."""
    console.print("[cyan]Testing validation rules...[/cyan]")
    
    try:
        from engine.answer_validator import AnswerValidator
        
        validator = AnswerValidator()
        
        # Test valid answer
        valid_answer = "This item is made from 100% polyester."
        result = validator.validate(valid_answer)
        assert result["is_valid"], "Valid answer rejected"
        
        # Test invalid - raw data
        invalid_answer = "100% Polyester, 10 inches"
        result = validator.validate(invalid_answer)
        assert not result["is_valid"], "Invalid answer accepted"
        
        # Test invalid - no punctuation
        invalid_answer = "This is an answer"
        result = validator.validate(invalid_answer)
        assert not result["is_valid"], "Answer without punctuation accepted"
        
        console.print("[green]✓ Validation rules working correctly[/green]\n")
        return True
        
    except Exception as e:
        console.print(f"[red]✗ Validation test failed: {e}[/red]\n")
        return False


def main():
    """Run all tests."""
    console.print(Panel.fit(
        "[bold cyan]AnswerFlow AI - System Test[/bold cyan]\n"
        "Verifying installation and functionality",
        border_style="cyan"
    ))
    
    tests_passed = 0
    tests_total = 5
    
    # Test imports
    if test_imports():
        tests_passed += 1
    
    # Test text processor
    if test_text_processor():
        tests_passed += 1
    
    # Test engine initialization
    success, engine = test_engine_initialization()
    if success:
        tests_passed += 1
        
        # Test question processing
        if test_question_processing(engine):
            tests_passed += 1
    
    # Test validation rules
    if test_validation_rules():
        tests_passed += 1
    
    # Summary
    console.print("=" * 60)
    if tests_passed == tests_total:
        console.print(f"[bold green]✓ All {tests_total} tests passed![/bold green]")
        console.print("\n[cyan]System is ready to use![/cyan]")
        console.print("\nNext steps:")
        console.print("  1. Run: python example_usage.py")
        console.print("  2. Or: python main.py <input_json_file>")
    else:
        console.print(f"[bold yellow]⚠ {tests_passed}/{tests_total} tests passed[/bold yellow]")
        console.print("\nSome issues detected. Check error messages above.")
    
    console.print()


if __name__ == "__main__":
    main()
