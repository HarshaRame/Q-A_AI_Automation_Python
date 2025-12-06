"""
AnswerFlow AI - Example Usage Script
Demonstrates how to use the AnswerFlow AI engine
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.answerflow_engine import AnswerFlowEngine
from rich.console import Console
from rich.panel import Panel

console = Console()


def example_single_question():
    """Example: Process a single question."""
    console.print(Panel.fit(
        "[bold cyan]Example 1: Single Question Processing[/bold cyan]",
        border_style="cyan"
    ))
    
    # Initialize engine
    engine = AnswerFlowEngine(config_path="config.yaml")
    
    # Sample question and product data
    question = "What is this item made of?"
    product_attributes = {
        'Fiber Content': '100% Polyester',
        'Material': 'Polyester',
        'Care Instructions': 'Machine Wash',
        'Color': 'Navy Blue'
    }
    
    # Process question
    answer = engine.process_question(question, product_attributes)
    
    # Display result
    console.print(f"\n[cyan]Question:[/cyan] {question}")
    console.print(f"[green]Answer:[/green] {answer}\n")


def example_detailed_processing():
    """Example: Get detailed processing information."""
    console.print(Panel.fit(
        "[bold cyan]Example 2: Detailed Processing[/bold cyan]",
        border_style="cyan"
    ))
    
    # Initialize engine
    engine = AnswerFlowEngine(config_path="config.yaml")
    
    question = "How do I wash this product?"
    product_attributes = {
        'Care Instructions': 'Machine wash cold. Tumble dry low.',
        'Material': '60% Cotton, 40% Polyester'
    }
    
    # Process with details
    result = engine.process_question(
        question, 
        product_attributes,
        return_details=True
    )
    
    # Display detailed results
    console.print(f"\n[cyan]Question:[/cyan] {question}")
    console.print(f"[green]Answer:[/green] {result['answer']}")
    console.print(f"\n[dim]Question Type:[/dim] {result['question_type']}")
    console.print(f"[dim]Classification Confidence:[/dim] {result['classification_confidence']:.2f}")
    console.print(f"[dim]Relevant Attributes Found:[/dim] {result['num_relevant_attributes']}")
    console.print(f"[dim]Answer Confidence:[/dim] {result['answer_confidence']:.2f}")
    console.print(f"[dim]Validation Passed:[/dim] {result['validation_passed']}")
    console.print(f"[dim]Used Fallback:[/dim] {result['used_fallback']}\n")


def example_batch_processing():
    """Example: Process multiple questions in batch."""
    console.print(Panel.fit(
        "[bold cyan]Example 3: Batch Processing[/bold cyan]",
        border_style="cyan"
    ))
    
    # Initialize engine
    engine = AnswerFlowEngine(config_path="config.yaml")
    
    # Sample batch data
    questions_data = [
        {
            'question_id': 'Q1',
            'question': 'What size is this?',
            'product_attributes': {
                'Size': 'Large',
                'Dimensions': '10 x 8 x 6 inches'
            }
        },
        {
            'question_id': 'Q2',
            'question': 'Is this machine washable?',
            'product_attributes': {
                'Care Instructions': 'Machine wash cold',
                'Material': 'Cotton'
            }
        },
        {
            'question_id': 'Q3',
            'question': 'What color is this available in?',
            'product_attributes': {
                'Color': 'Available in Red, Blue, and Green'
            }
        }
    ]
    
    # Process batch
    results = engine.process_batch(questions_data)
    
    # Display results
    console.print(f"\n[cyan]Processed {len(results)} questions:[/cyan]\n")
    for result in results:
        console.print(f"[dim]Q{result['question_id']}:[/dim] {result['question']}")
        console.print(f"[green]A:[/green] {result['answer']}")
        console.print()


def example_statistics():
    """Example: View processing statistics."""
    console.print(Panel.fit(
        "[bold cyan]Example 4: Statistics Tracking[/bold cyan]",
        border_style="cyan"
    ))
    
    # Initialize engine
    engine = AnswerFlowEngine(config_path="config.yaml")
    
    # Process some questions
    test_data = [
        ("What is the material?", {'Material': '100% Cotton'}),
        ("How big is this?", {'Dimensions': '12 inches'}),
        ("Can I wash this?", {'Care Instructions': 'Hand wash only'}),
        ("What color is it?", {}),  # No color data - should fallback
    ]
    
    for question, attrs in test_data:
        engine.process_question(question, attrs)
    
    # Get statistics
    stats = engine.get_statistics()
    
    # Display statistics
    console.print("\n[cyan]Processing Statistics:[/cyan]")
    console.print(f"Total Processed: {stats['total_processed']}")
    console.print(f"Successful: {stats['successful']}")
    console.print(f"Fallback: {stats['fallback']}")
    console.print(f"Success Rate: {stats['success_rate']:.1%}")
    console.print(f"Fallback Rate: {stats['fallback_rate']:.1%}")
    
    console.print(f"\n[cyan]By Question Type:[/cyan]")
    for q_type, count in stats['by_question_type'].items():
        console.print(f"  {q_type}: {count}")
    
    console.print()


def main():
    """Run all examples."""
    console.print("\n[bold]AnswerFlow AI - Usage Examples[/bold]\n")
    
    try:
        example_single_question()
        input("Press Enter to continue to next example...")
        
        example_detailed_processing()
        input("Press Enter to continue to next example...")
        
        example_batch_processing()
        input("Press Enter to continue to next example...")
        
        example_statistics()
        
        console.print("[bold green]All examples completed![/bold green]\n")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
