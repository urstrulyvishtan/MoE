"""
Dataset loading for TinyStories and OpenWebText.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, List
import pickle
import requests
from tqdm import tqdm
import json

try:
    from transformers import GPT2Tokenizer
except ImportError:
    print("Warning: transformers not installed. Please install with: pip install transformers")
    GPT2Tokenizer = None


class TextDataset(Dataset):
    """Dataset for text data with tokenization."""
    
    def __init__(
        self,
        texts: List[str],
        tokenizer,
        max_seq_len: int = 512,
    ):
        """
        Initialize text dataset.
        
        Args:
            texts: List of text strings
            tokenizer: Tokenizer instance
            max_seq_len: Maximum sequence length
        """
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Get tokenized text.
        
        Args:
            idx: Sample index
            
        Returns:
            Tokenized text as tensor [seq_len]
        """
        text = self.texts[idx]
        
        # Tokenize
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        
        # Truncate or pad to max_seq_len
        if len(tokens) > self.max_seq_len:
            tokens = tokens[:self.max_seq_len]
        else:
            tokens = tokens + [self.tokenizer.eos_token_id] * (self.max_seq_len - len(tokens))
        
        return torch.tensor(tokens, dtype=torch.long)


def download_tinystories(data_path: str, cache_dir: str) -> str:
    """
    Download TinyStories dataset.
    
    Args:
        data_path: Path to data directory
        cache_dir: Path to cache directory
        
    Returns:
        Path to dataset file
    """
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    
    dataset_path = os.path.join(cache_dir, "tinystories.txt")
    
    if os.path.exists(dataset_path):
        print(f"TinyStories already exists at {dataset_path}")
        return dataset_path
    
    # TinyStories dataset URL (using a subset)
    # For full dataset, use: https://huggingface.co/datasets/roneneldan/TinyStories
    # For demo purposes, we'll create a placeholder that uses a simple corpus
    print("TinyStories dataset not found. Creating a simple text corpus...")
    print("For full TinyStories, download from: https://huggingface.co/datasets/roneneldan/TinyStories")
    
    # Create a simple text corpus for demonstration
    simple_texts = [
        "Once upon a time, there was a little girl named Alice.",
        "She lived in a small village with her family.",
        "Every day, Alice would go to the forest to play.",
        "One day, she found a magical tree.",
        "The tree could talk and tell wonderful stories.",
        "Alice visited the tree every day to hear new stories.",
        "The stories taught Alice many important lessons.",
        "Alice grew up to be a wise and kind person.",
        "She always remembered the magical tree and its stories.",
        "The end of one story is the beginning of another.",
    ] * 10000  # Repeat to create a larger corpus
    
    with open(dataset_path, 'w', encoding='utf-8') as f:
        for text in tqdm(simple_texts, desc="Creating dataset"):
            f.write(text + "\n")
    
    print(f"Created dataset at {dataset_path}")
    return dataset_path


def load_tinystories(
    data_path: str,
    cache_dir: str,
    max_samples: Optional[int] = None,
) -> List[str]:
    """
    Load TinyStories dataset.
    
    Args:
        data_path: Path to data directory
        cache_dir: Path to cache directory
        max_samples: Maximum number of samples to load (None for all)
        
    Returns:
        List of text strings
    """
    dataset_path = download_tinystories(data_path, cache_dir)
    
    texts = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples is not None and i >= max_samples:
                break
            line = line.strip()
            if line:
                texts.append(line)
    
    print(f"Loaded {len(texts)} samples from TinyStories")
    return texts


def download_openwebtext_subset(data_path: str, cache_dir: str, max_size_mb: int = 100) -> str:
    """
    Download a subset of OpenWebText dataset.
    
    Args:
        data_path: Path to data directory
        cache_dir: Path to cache directory
        max_size_mb: Maximum size in MB to download
        
    Returns:
        Path to dataset file
    """
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    
    dataset_path = os.path.join(cache_dir, "openwebtext_subset.txt")
    
    if os.path.exists(dataset_path):
        print(f"OpenWebText subset already exists at {dataset_path}")
        return dataset_path
    
    print("OpenWebText subset not found.")
    print("For full OpenWebText, download from: https://huggingface.co/datasets/openwebtext")
    print("Creating a simple text corpus for demonstration...")
    
    # Create a simple text corpus
    simple_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a powerful tool for solving complex problems.",
        "Neural networks can learn patterns from data.",
        "Deep learning has revolutionized many fields.",
        "Natural language processing enables computers to understand text.",
        "Transformers are state-of-the-art models for NLP.",
        "Mixture of Experts allows models to scale efficiently.",
        "Sparse models can achieve better performance with fewer active parameters.",
        "Training large models requires careful optimization.",
        "Research in AI continues to advance rapidly.",
    ] * 10000
    
    with open(dataset_path, 'w', encoding='utf-8') as f:
        for text in tqdm(simple_texts, desc="Creating dataset"):
            f.write(text + "\n")
    
    print(f"Created dataset at {dataset_path}")
    return dataset_path


def load_openwebtext_subset(
    data_path: str,
    cache_dir: str,
    max_samples: Optional[int] = None,
    max_size_mb: int = 100,
) -> List[str]:
    """
    Load OpenWebText subset.
    
    Args:
        data_path: Path to data directory
        cache_dir: Path to cache directory
        max_samples: Maximum number of samples to load
        max_size_mb: Maximum size in MB
        
    Returns:
        List of text strings
    """
    dataset_path = download_openwebtext_subset(data_path, cache_dir, max_size_mb)
    
    texts = []
    file_size = 0
    max_size_bytes = max_size_mb * 1024 * 1024
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples is not None and i >= max_samples:
                break
            line = line.strip()
            if line:
                texts.append(line)
                file_size += len(line.encode('utf-8'))
                if file_size >= max_size_bytes:
                    break
    
    print(f"Loaded {len(texts)} samples from OpenWebText subset")
    return texts


def get_tokenizer(vocab_size: int = 50257):
    """
    Get GPT-2 tokenizer.
    
    Args:
        vocab_size: Vocabulary size
        
    Returns:
        Tokenizer instance
    """
    if GPT2Tokenizer is None:
        raise ImportError("transformers library is required. Install with: pip install transformers")
    
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    
    # Ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return tokenizer


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create DataLoader for dataset.
    
    Args:
        dataset: Dataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        
    Returns:
        DataLoader instance
    """
    # For MPS, use persistent_workers to avoid reinitialization overhead
    persistent_workers = num_workers > 0
    prefetch_factor = 2 if num_workers > 0 else None
    
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,  # MPS doesn't support pin_memory
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )


def prepare_dataset(
    dataset_name: str,
    data_path: str,
    cache_dir: str,
    tokenizer,
    max_seq_len: int = 512,
    max_samples: Optional[int] = None,
    train_split: float = 0.9,
) -> tuple[Dataset, Dataset]:
    """
    Prepare train and validation datasets.
    
    Args:
        dataset_name: Name of dataset ("tinystories" or "openwebtext")
        data_path: Path to data directory
        cache_dir: Path to cache directory
        tokenizer: Tokenizer instance
        max_seq_len: Maximum sequence length
        max_samples: Maximum number of samples
        train_split: Fraction of data for training
        
    Returns:
        train_dataset: Training dataset
        val_dataset: Validation dataset
    """
    if dataset_name.lower() == "tinystories":
        texts = load_tinystories(data_path, cache_dir, max_samples)
    elif dataset_name.lower() == "openwebtext":
        texts = load_openwebtext_subset(data_path, cache_dir, max_samples=max_samples)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Split into train and validation
    split_idx = int(len(texts) * train_split)
    train_texts = texts[:split_idx]
    val_texts = texts[split_idx:]
    
    # Create datasets
    train_dataset = TextDataset(train_texts, tokenizer, max_seq_len)
    val_dataset = TextDataset(val_texts, tokenizer, max_seq_len)
    
    print(f"Created train dataset with {len(train_dataset)} samples")
    print(f"Created validation dataset with {len(val_dataset)} samples")
    
    return train_dataset, val_dataset

