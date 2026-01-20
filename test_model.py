#!/usr/bin/env python3
"""
Test script for BERT classifier on test.csv file.
Evaluates model performance and generates detailed metrics.
"""

import torch
import pandas as pd
import json
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
import argparse
from pathlib import Path


def get_device():
    """Get the best available device (MPS > CPU)."""
    if torch.backends.mps.is_available():
        print("Using MPS (Metal) acceleration")
        return torch.device("mps")
    else:
        print("Using CPU")
        return torch.device("cpu")


def load_model(model_dir: str, device: torch.device):
    """Load the trained model and tokenizer."""
    print(f"Loading model from {model_dir}...")

    tokenizer = DistilBertTokenizer.from_pretrained(model_dir)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir)
    model = model.to(device)
    model.eval()

    # Load class mappings
    with open(f"{model_dir}/id_to_class.json", "r") as f:
        id_to_class = json.load(f)
        # Convert string keys to int
        id_to_class = {int(k): v for k, v in id_to_class.items()}

    # Load class_to_id for label mapping
    with open(f"{model_dir}/class_to_id.json", "r") as f:
        class_to_id = json.load(f)

    print(f"Model loaded. Number of classes: {len(id_to_class)}")
    return model, tokenizer, id_to_class, class_to_id


def predict_batch(
    model, tokenizer, queries: list, device: torch.device, max_length: int = 128
):
    """Predict classes for a batch of queries."""
    with torch.inference_mode():
        # Tokenize batch
        encodings = tokenizer(
            queries,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

        # Move to device
        input_ids = encodings["input_ids"].to(device)
        attention_mask = encodings["attention_mask"].to(device)

        # Predict
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        # Get predictions
        probs = torch.softmax(logits, dim=-1)
        pred_ids = torch.argmax(probs, dim=-1).cpu().numpy()
        confidences = torch.max(probs, dim=-1)[0].cpu().numpy()

        return pred_ids, confidences


def main():
    parser = argparse.ArgumentParser(description="Test BERT Classifier on test.csv")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="model",
        help="Directory containing the trained model",
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default="test.csv",
        help="Path to test CSV file",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="test_results.txt",
        help="Output file for test results",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for inference",
    )

    args = parser.parse_args()

    print("=" * 80)
    print("Testing BERT Classifier")
    print("=" * 80)
    print()

    # Check if files exist
    if not Path(args.model_dir).exists():
        print(f"Error: Model directory '{args.model_dir}' not found!")
        return

    if not Path(args.test_file).exists():
        print(f"Error: Test file '{args.test_file}' not found!")
        return

    # Get device
    device = get_device()
    print()

    # Load model
    model, tokenizer, id_to_class, class_to_id = load_model(args.model_dir, device)
    print()

    # Load test data
    print(f"Loading test data from {args.test_file}...")
    test_df = pd.read_csv(args.test_file)
    print(f"Loaded {len(test_df)} test samples")
    print()

    # Map labels to IDs
    test_df["label_id"] = test_df["label"].map(class_to_id)

    # Check for missing labels
    missing_labels = test_df[test_df["label_id"].isna()]
    if len(missing_labels) > 0:
        print(
            f"Warning: {len(missing_labels)} samples have labels not in class mapping:"
        )
        print(missing_labels[["query", "label"]].head())
        print()
        test_df = test_df.dropna(subset=["label_id"])

    test_df["label_id"] = test_df["label_id"].astype(int)

    # Get queries and true labels
    queries = test_df["query"].tolist()
    true_labels = test_df["label_id"].tolist()

    # Make predictions in batches
    print("Making predictions...")
    all_pred_ids = []
    all_confidences = []

    for i in range(0, len(queries), args.batch_size):
        batch_queries = queries[i : i + args.batch_size]
        pred_ids, confidences = predict_batch(model, tokenizer, batch_queries, device)
        all_pred_ids.extend(pred_ids)
        all_confidences.extend(confidences)

        if (i + args.batch_size) % 100 == 0:
            print(
                f"  Processed {min(i + args.batch_size, len(queries))}/{len(queries)} samples"
            )

    print(f"Completed predictions for {len(queries)} samples")
    print()

    # Convert to numpy arrays
    true_labels = np.array(true_labels)
    pred_ids = np.array(all_pred_ids)
    confidences = np.array(all_confidences)

    # Calculate metrics
    print("Calculating metrics...")
    accuracy = accuracy_score(true_labels, pred_ids)
    f1_macro = f1_score(true_labels, pred_ids, average="macro")
    f1_weighted = f1_score(true_labels, pred_ids, average="weighted")

    # Get unique labels present in the data
    unique_labels = sorted(set(list(true_labels) + list(pred_ids)))

    # Get class names for reporting (only for classes present in data)
    class_names = [id_to_class[i] for i in unique_labels]

    # Classification report - explicitly specify labels parameter
    report = classification_report(
        true_labels,
        pred_ids,
        labels=unique_labels,
        target_names=class_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )

    # Confusion matrix - explicitly specify labels
    cm = confusion_matrix(true_labels, pred_ids, labels=unique_labels)

    # Print results
    print()
    print("=" * 80)
    print("Test Results")
    print("=" * 80)
    print(f"Total samples: {len(queries)}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"F1 Score (macro): {f1_macro:.4f}")
    print(f"F1 Score (weighted): {f1_weighted:.4f}")
    print()

    print("Classification Report:")
    print(
        classification_report(
            true_labels,
            pred_ids,
            labels=unique_labels,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    print(f"\nConfusion Matrix Shape: {cm.shape}")
    print("(Rows = True labels, Columns = Predicted labels)")
    print()

    # Save detailed results to file
    print(f"Saving detailed results to {args.output_file}...")
    with open(args.output_file, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("BERT Classifier Test Results\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Test file: {args.test_file}\n")
        f.write(f"Model directory: {args.model_dir}\n")
        f.write(f"Total samples: {len(queries)}\n\n")

        f.write("Overall Metrics:\n")
        f.write(f"  Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n")
        f.write(f"  F1 Score (macro): {f1_macro:.4f}\n")
        f.write(f"  F1 Score (weighted): {f1_weighted:.4f}\n\n")

        f.write("Classification Report:\n")
        f.write(
            classification_report(
                true_labels,
                pred_ids,
                labels=unique_labels,
                target_names=class_names,
                digits=4,
                zero_division=0,
            )
        )
        f.write("\n")

        f.write("Confusion Matrix:\n")
        f.write(str(cm))
        f.write("\n\n")

        f.write("Per-Class Metrics:\n")
        for class_name in class_names:
            if class_name in report:
                metrics = report[class_name]
                f.write(f"\n{class_name}:\n")
                f.write(f"  Precision: {metrics['precision']:.4f}\n")
                f.write(f"  Recall: {metrics['recall']:.4f}\n")
                f.write(f"  F1-Score: {metrics['f1-score']:.4f}\n")
                f.write(f"  Support: {int(metrics['support'])}\n")

        f.write("\n\n" + "=" * 80 + "\n")
        f.write("Sample Predictions (First 20)\n")
        f.write("=" * 80 + "\n\n")

        for i in range(min(20, len(queries))):
            true_label = id_to_class[true_labels[i]]
            pred_label = id_to_class[pred_ids[i]]
            confidence = confidences[i]
            correct = "✓" if true_labels[i] == pred_ids[i] else "✗"

            f.write(f"{correct} Query: {queries[i]}\n")
            f.write(f"   True: {true_label}\n")
            f.write(f"   Pred: {pred_label} (confidence: {confidence:.4f})\n\n")

        # Write all predictions to CSV
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("All Predictions\n")
        f.write("=" * 80 + "\n\n")

        results_df = pd.DataFrame(
            {
                "query": queries,
                "true_label": [id_to_class[label] for label in true_labels],
                "predicted_label": [id_to_class[label] for label in pred_ids],
                "confidence": confidences,
                "correct": true_labels == pred_ids,
            }
        )

        f.write(results_df.to_string(index=False))

    # Also save predictions to CSV
    csv_output = args.output_file.replace(".txt", "_predictions.csv")
    results_df = pd.DataFrame(
        {
            "query": queries,
            "true_label": [id_to_class[label] for label in true_labels],
            "predicted_label": [id_to_class[label] for label in pred_ids],
            "confidence": confidences,
            "correct": true_labels == pred_ids,
        }
    )
    results_df.to_csv(csv_output, index=False)
    print(f"Predictions saved to {csv_output}")

    print()
    print("=" * 80)
    print("Testing Complete!")
    print("=" * 80)
    print(f"Results saved to: {args.output_file}")
    print(f"Predictions CSV saved to: {csv_output}")


if __name__ == "__main__":
    main()
