"""
AnswerFlow AI - Main Entry Point
Integrates preprocessor and ML engine for complete end-to-end pipeline
"""

import os
import sys
import json
import csv
import argparse
import tkinter as tk
from tkinter import filedialog
from datetime import datetime
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich import box

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.answerflow_engine import AnswerFlowEngine
from utils.logger import setup_logger

# Determine log directory relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(script_dir, 'logs')

console = Console()
logger = setup_logger("answerflow_ai_main", log_dir=log_dir)


def load_preprocessed_data(json_path: str) -> dict:
    """
    Load preprocessed data from JSON file.
    
    Args:
        json_path: Path to preprocessed JSON file
        
    Returns:
        Loaded data dict
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Loaded preprocessed data from {json_path}")
        return data
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        raise


def process_questions_with_ai(data: dict, engine: AnswerFlowEngine) -> list:
    """
    Process all questions using AnswerFlow AI engine.
    
    Args:
        data: Preprocessed data dict
        engine: AnswerFlowEngine instance
        
    Returns:
        List of results
    """
    # Check if using new format (products) or old format (column_data)
    if 'products' in data:
        # New format
        products = data.get('products', {})
        all_results = []
        total_questions = sum(len(product.get('questions', [])) for product in products.values())
        
        console.print(f"\n[cyan]Processing {total_questions} questions with AnswerFlow AI...[/cyan]")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console
        ) as progress:
            
            task = progress.add_task("[cyan]Generating answers...", total=total_questions)
            processed = 0
            
            for product_id, product_data in products.items():
                questions = product_data.get('questions', [])
                product_attributes_str = product_data.get('product_attributes', '{}')
                
                # Parse product attributes
                try:
                    product_attributes = json.loads(product_attributes_str) if isinstance(product_attributes_str, str) else product_attributes_str
                except:
                    product_attributes = {}
                
                # Process each question
                for question_data in questions:
                    question_text = question_data.get('question_title', '')
                    question_id = question_data.get('question_id', '')
                    
                    if not question_text:
                        continue
                    
                    # Generate answer using AI
                    result = engine.process_question(
                        question=question_text,
                        product_attributes=product_attributes,
                        return_details=True
                    )
                    
                    # Add to results
                    result['question_id'] = question_id
                    result['product_id'] = product_id
                    result['question_text'] = question_text  # Store the question text
                    all_results.append(result)
                    
                    processed += 1
                    progress.update(task, advance=1, description=f"[cyan]Processing... ({processed}/{total_questions})")
        
    else:
        # Old format (column_data from AnswerFlow preprocessor)
        column_data = data.get('column_data', [])
        all_results = []
        
        # Count total questions
        total_questions = 0
        for row in column_data:
            if len(row) >= 6:
                questions = row[5]  # questions array is index 5
                total_questions += len(questions)
        
        console.print(f"\n[cyan]Processing {total_questions} questions with AnswerFlow AI...[/cyan]")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console
        ) as progress:
            
            task = progress.add_task("[cyan]Generating answers...", total=total_questions)
            processed = 0
            
            for row in column_data:
                if len(row) < 6:
                    continue
                
                product_id = row[0]
                product_name = row[1]
                brand_name = row[2]
                product_attributes = row[3] if isinstance(row[3], dict) else {}
                warranties = row[4] if len(row) > 4 else []
                questions = row[5]
                
                # Process each question
                for question_array in questions:
                    if len(question_array) < 3:
                        continue
                    
                    question_id = question_array[0]
                    question_text = question_array[1]
                    
                    if not question_text:
                        continue
                    
                    # Generate answer using AI
                    result = engine.process_question(
                        question=question_text,
                        product_attributes=product_attributes,
                        return_details=True
                    )
                    
                    # Add metadata
                    result['question_id'] = question_id
                    result['product_id'] = product_id
                    result['product_name'] = product_name
                    result['brand_name'] = brand_name
                    result['question_text'] = question_text  # Store the question text
                    
                    all_results.append(result)
                    
                    processed += 1
                    progress.update(task, advance=1, description=f"[cyan]Processing... ({processed}/{total_questions})")
    
    logger.info(f"Processed {len(all_results)} questions")
    return all_results


def save_results(results: list, output_path: str, source_data: dict = None):
    """
    Save results to both CSV and JSON files.
    
    Args:
        results: List of result dicts
        output_path: Output file path (base)
        source_data: Original preprocessed data for product names/brands
    """
    try:
        # Determine output paths
        base_path = os.path.splitext(output_path)[0]
        csv_path = base_path + '.csv'
        json_path = base_path + '_detailed.json'
        
        # Save detailed JSON
        output_data = {
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'total_questions': len(results),
                'engine': 'AnswerFlow AI',
                'version': '1.0.0'
            },
            'results': results
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        json_size = os.path.getsize(json_path)
        console.print(f"[green]✓ Detailed JSON saved: {os.path.basename(json_path)} ({json_size:,} bytes)[/green]")
        logger.info(f"Detailed JSON saved to {json_path}")
        
        # Save CSV (compatible with AnswerFlow format)
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Write header
            writer.writerow(['product_id', 'product_name', 'brand_name', 'question_id', 'question_text', 'answer'])
            
            # Write data
            for result in results:
                product_id = result.get('product_id', '')
                question_id = result.get('question_id', '')
                # The question text is stored in the result during processing
                question = result.get('question_text', result.get('question', ''))
                answer = result.get('answer', '')
                
                # Get product details - check if already in result or need to fetch from source
                product_name = result.get('product_name', '')
                brand_name = result.get('brand_name', '')
                
                # If not in result, try to get from source data
                if not product_name and source_data:
                    if 'products' in source_data:
                        product_data = source_data.get('products', {}).get(product_id, {})
                        product_name = product_data.get('product_name', '')
                        brand_name = product_data.get('brand_name', '')
                    elif 'column_data' in source_data:
                        # Find in column_data
                        for row in source_data.get('column_data', []):
                            if len(row) > 0 and row[0] == product_id:
                                product_name = row[1] if len(row) > 1 else ''
                                brand_name = row[2] if len(row) > 2 else ''
                                break
                
                writer.writerow([
                    product_id,
                    product_name,
                    brand_name,
                    question_id,
                    question,
                    answer
                ])
        
        csv_size = os.path.getsize(csv_path)
        console.print(f"[green]✓ CSV results saved: {os.path.basename(csv_path)} ({csv_size:,} bytes)[/green]")
        logger.info(f"CSV results saved to {csv_path}")
        
    except Exception as e:
        logger.error(f"Failed to save results: {e}")
        raise


def print_statistics(stats: dict):
    """Print processing statistics table."""
    table = Table(title="\nProcessing Statistics", box=box.ROUNDED, show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="green", justify="right")
    
    table.add_row("Total Questions", str(stats.get('total_processed', 0)))
    table.add_row("Successful Answers", str(stats.get('successful', 0)))
    table.add_row("Fallback Used", str(stats.get('fallback', 0)), 
                  style="yellow" if stats.get('fallback', 0) > 0 else "green")
    
    if stats.get('total_processed', 0) > 0:
        success_rate = stats.get('success_rate', 0) * 100
        fallback_rate = stats.get('fallback_rate', 0) * 100
        table.add_row("Success Rate", f"{success_rate:.1f}%")
        table.add_row("Fallback Rate", f"{fallback_rate:.1f}%")
    
    console.print(table)
    
    # Question types breakdown
    if stats.get('by_question_type'):
        type_table = Table(title="\nQuestion Types Distribution", box=box.ROUNDED)
        type_table.add_column("Question Type", style="cyan")
        type_table.add_column("Count", style="green", justify="right")
        
        for q_type, count in sorted(stats['by_question_type'].items(), key=lambda x: x[1], reverse=True):
            type_table.add_row(q_type, str(count))
        
        console.print(type_table)


def select_file():
    """Open Windows file dialog to select input file."""
    root = tk.Tk()
    root.withdraw()
    
    file_path = filedialog.askopenfilename(
        title="Select CSV or JSON file with questions",
        filetypes=[
            ("CSV and JSON files", "*.csv;*.json"),
            ("CSV files", "*.csv"),
            ("JSON files", "*.json"),
            ("All files", "*.*")
        ]
    )
    
    root.destroy()
    return file_path


def run_preprocessor(csv_path: str) -> str:
    """
    Run the preprocessor on CSV file.
    
    Args:
        csv_path: Path to CSV file
        
    Returns:
        Path to generated JSON file
    """
    console.print("\n[cyan]Running preprocessor...[/cyan]")
    
    try:
        # Import preprocessor from AnswerFlow
        preprocessor_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'AnswerFlow'
        )
        
        if preprocessor_dir not in sys.path:
            sys.path.insert(0, preprocessor_dir)
        
        from answerflow_preprocessor import AnswerFlowPreprocessor
        
        # Determine output path
        output_dir = os.path.dirname(csv_path)
        output_file = os.path.join(output_dir, "answerflow_ai_preprocessed.json")
        
        # Run preprocessor
        preprocessor = AnswerFlowPreprocessor(max_workers=20)
        output_path = preprocessor.run_full_pipeline(csv_path, output_file)
        
        console.print(f"[green]✓ Preprocessor completed[/green]")
        logger.info(f"Preprocessed data saved to: {output_path}")
        
        return output_path
        
    except Exception as e:
        console.print(f"[red]✗ Preprocessor failed: {e}[/red]")
        logger.error(f"Preprocessor error: {e}", exc_info=True)
        raise


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='AnswerFlow AI - Question Answering Engine')
    parser.add_argument('input', nargs='?', help='Input CSV or JSON file (optional, uses file dialog if not provided)')
    parser.add_argument('-o', '--output', help='Output JSON file', default=None)
    parser.add_argument('-c', '--config', help='Config YAML file', default='config.yaml')
    parser.add_argument('--no-stats', action='store_true', help='Skip statistics display')
    parser.add_argument('--no-preprocess', action='store_true', help='Skip preprocessing (input must be JSON)')
    
    args = parser.parse_args()
    
    # Print header
    console.print(Panel.fit(
        "[bold cyan]AnswerFlow AI[/bold cyan]\n"
        "Machine Learning-Powered Question Answering Engine\n"
        "[dim]Using: Transformers, Sentence-BERT, TextBlob, scikit-learn[/dim]",
        border_style="cyan"
    ))
    
    # Get input file
    input_file = args.input
    
    if not input_file:
        # Use file dialog
        console.print("[cyan]Opening file browser...[/cyan]")
        input_file = select_file()
        if not input_file:
            console.print("[yellow]No file selected. Exiting.[/yellow]")
            return 0
    
    # Check input file exists
    if not os.path.exists(input_file):
        console.print(f"[red]✗ Error: Input file not found: {input_file}[/red]")
        return 1
    
    # Determine if input is CSV or JSON
    file_ext = os.path.splitext(input_file)[1].lower()
    
    # Handle CSV input - run preprocessor
    if file_ext == '.csv' and not args.no_preprocess:
        console.print(f"[cyan]Input: CSV file - {os.path.basename(input_file)}[/cyan]")
        console.print("[cyan]Running preprocessor first...[/cyan]")
        
        try:
            json_input = run_preprocessor(input_file)
            input_file = json_input
        except Exception as e:
            console.print(f"[red]✗ Preprocessing failed: {e}[/red]")
            return 1
    elif file_ext == '.csv' and args.no_preprocess:
        console.print("[red]✗ Error: CSV input requires preprocessing. Remove --no-preprocess flag.[/red]")
        return 1
    
    # Set output path
    if args.output is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_dir = os.path.dirname(input_file) or '.'
        # Default output name
        args.output = os.path.join(output_dir, f"Processed_AI_Answers.csv")
    
    # Set config path relative to script directory
    config_path = args.config
    if not os.path.isabs(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, config_path)
    
    try:
        # Initialize engine
        console.print("\n[cyan]Initializing AnswerFlow AI Engine...[/cyan]")
        engine = AnswerFlowEngine(config_path=config_path)
        console.print("[green]✓ Engine initialized[/green]")
        
        # Load preprocessed data
        console.print(f"\n[cyan]Loading input data: {os.path.basename(input_file)}[/cyan]")
        data = load_preprocessed_data(input_file)
        console.print("[green]✓ Data loaded[/green]")
        
        # Process questions
        results = process_questions_with_ai(data, engine)
        
        # Save results
        console.print(f"\n[cyan]Saving results...[/cyan]")
        save_results(results, args.output, source_data=data)
        
        # Print statistics
        if not args.no_stats:
            stats = engine.get_statistics()
            print_statistics(stats)
        
        console.print("\n[bold green]✓ Processing completed successfully![/bold green]")
        logger.info("AnswerFlow AI processing completed")
        
        return 0
        
    except Exception as e:
        console.print(f"\n[bold red]✗ Error: {e}[/bold red]")
        logger.error(f"Processing failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
