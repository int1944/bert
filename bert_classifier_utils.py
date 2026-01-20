"""
Utility functions for BERT classifier training and inference.
"""

import json
import pandas as pd
from torch.utils.data import Dataset
from typing import Dict, List, Tuple
import torch


class TravelQueryDataset(Dataset):
    """PyTorch Dataset for travel query classification."""

    def __init__(
        self, queries: List[str], labels: List[int], tokenizer, max_length: int = 128
    ):
        """
        Args:
            queries: List of query strings
            labels: List of label IDs (integers)
            tokenizer: Hugging Face tokenizer
            max_length: Maximum sequence length
        """
        self.queries = queries
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        query = str(self.queries[idx])
        label = self.labels[idx]

        # Tokenize
        encoding = self.tokenizer(
            query,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_classes_mapping(classes_file: str = "classes.json") -> Dict[str, int]:
    """Load class name to ID mapping from JSON file."""
    with open(classes_file, "r") as f:
        return json.load(f)


def get_id_to_class_mapping(classes_mapping: Dict[str, int]) -> Dict[int, str]:
    """Create reverse mapping from ID to class name."""
    return {v: k for k, v in classes_mapping.items()}


def load_and_preprocess_data(
    csv_file: str,
    classes_file: str = "classes.json",
    train_split: float = 0.8,
    val_split: float = 0.1,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, int], Dict[int, str]]:
    """
    Load CSV data and split into train/val/test sets.

    Returns:
        train_df, val_df, test_df, class_to_id, id_to_class
    """
    # Load data
    df = pd.read_csv(csv_file)

    # Load class mapping
    class_to_id = load_classes_mapping(classes_file)
    id_to_class = get_id_to_class_mapping(class_to_id)

    # Map labels to IDs
    df["label_id"] = df["label"].map(class_to_id)

    # Remove any rows with NaN labels (shouldn't happen, but safety check)
    df = df.dropna(subset=["label_id"])
    df["label_id"] = df["label_id"].astype(int)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Split
    n_total = len(df)
    n_train = int(n_total * train_split)
    n_val = int(n_total * val_split)

    train_df = df[:n_train]
    val_df = df[n_train : n_train + n_val]
    test_df = df[n_train + n_val :]

    print(f"Dataset split:")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val: {len(val_df)} samples")
    print(f"  Test: {len(test_df)} samples")
    print(f"  Total classes: {len(class_to_id)}")

    return train_df, val_df, test_df, class_to_id, id_to_class


def compute_metrics(eval_pred):
    """Compute metrics for Hugging Face Trainer."""
    from sklearn.metrics import accuracy_score, f1_score
    import numpy as np

    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro")

    return {"accuracy": accuracy, "f1_macro": f1}
