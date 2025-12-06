"""
Download Models Helper Script
Manually downloads required models for offline use or SSL issues
"""

import os
import ssl
import warnings

# Disable SSL verification for corporate networks with SSL inspection
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_OFFLINE'] = '0'

# Monkey patch SSL context
try:
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context
except:
    pass

# Suppress warnings
warnings.filterwarnings('ignore')

# Patch requests to disable SSL verification
try:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    # Monkey patch requests Session
    import requests
    from functools import partialmethod
    requests.Session.request = partialmethod(requests.Session.request, verify=False)
    requests.request = partialmethod(requests.request, verify=False)
except:
    pass

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()


def download_sentence_transformer():
    """Download sentence transformer model."""
    console.print("\n[cyan]Downloading Sentence Transformer model...[/cyan]")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task(f"[cyan]Downloading {model_name}...", total=None)
            
            model = SentenceTransformer(model_name)
            
            progress.update(task, description="[green]✓ Model downloaded")
        
        console.print(f"[green]✓ Model saved to cache: ~/.cache/huggingface/[/green]")
        
        # Test the model
        console.print("\n[cyan]Testing model...[/cyan]")
        embedding = model.encode("Test sentence")
        console.print(f"[green]✓ Model working! Embedding size: {len(embedding)}[/green]")
        
        return True
        
    except Exception as e:
        console.print(f"[red]✗ Failed to download model: {e}[/red]")
        console.print("\n[yellow]Alternative: Download manually from:[/yellow]")
        console.print("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2")
        return False


def download_transformers_model():
    """Download transformers model (optional)."""
    console.print("\n[cyan]Downloading Transformers model (optional)...[/cyan]")
    
    try:
        from transformers import AutoTokenizer, AutoModel
        
        model_name = "distilbert-base-uncased"
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task(f"[cyan]Downloading {model_name}...", total=None)
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            
            progress.update(task, description="[green]✓ Model downloaded")
        
        console.print(f"[green]✓ Model saved to cache[/green]")
        return True
        
    except Exception as e:
        console.print(f"[yellow]⚠ Optional model download failed: {e}[/yellow]")
        console.print("[dim]This is optional - rule-based classification will be used[/dim]")
        return False


def download_nltk_data():
    """Download NLTK data."""
    console.print("\n[cyan]Downloading NLTK data...[/cyan]")
    
    try:
        import nltk
        
        datasets = ['punkt', 'stopwords', 'averaged_perceptron_tagger']
        
        for dataset in datasets:
            try:
                nltk.data.find(f'tokenizers/{dataset}' if dataset == 'punkt' else f'corpora/{dataset}')
                console.print(f"[dim]✓ {dataset} already downloaded[/dim]")
            except LookupError:
                console.print(f"[cyan]Downloading {dataset}...[/cyan]")
                nltk.download(dataset, quiet=True)
                console.print(f"[green]✓ {dataset} downloaded[/green]")
        
        return True
        
    except Exception as e:
        console.print(f"[yellow]⚠ NLTK download failed: {e}[/yellow]")
        return False


def main():
    """Download all required models."""
    console.print("[bold cyan]AnswerFlow AI - Model Downloader[/bold cyan]")
    console.print("[dim]This script downloads required ML models[/dim]")
    
    success_count = 0
    
    # Download NLTK data
    if download_nltk_data():
        success_count += 1
    
    # Download sentence transformer (required)
    if download_sentence_transformer():
        success_count += 1
    else:
        console.print("\n[red]✗ Required model download failed![/red]")
        console.print("\n[yellow]Workaround:[/yellow]")
        console.print("1. Download from: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2")
        console.print("2. Extract to: ~/.cache/huggingface/hub/")
        return
    
    # Download transformers model (optional)
    download_transformers_model()
    
    console.print("\n" + "="*60)
    console.print("[bold green]✓ Model download complete![/bold green]")
    console.print("\nYou can now run:")
    console.print("  python test_system.py")
    console.print("  python example_usage.py")
    console.print()


if __name__ == "__main__":
    main()
