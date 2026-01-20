#!/usr/bin/env python3
"""
Train DistilBERT classifier for travel query classification.
Optimized for latency with MPS acceleration on Mac.
"""

import os
import torch
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    Trainer,
    TrainingArguments,
)
from bert_classifier_utils import (
    load_and_preprocess_data,
    TravelQueryDataset,
    compute_metrics,
    get_id_to_class_mapping,
)
from sklearn.metrics import classification_report, confusion_matrix
import json
import numpy as np


def get_device():
    """Get the best available device (MPS > CPU)."""
    if torch.backends.mps.is_available():
        print("Using MPS (Metal) acceleration")
        return torch.device("mps")
    else:
        print("MPS not available, using CPU")
        return torch.device("cpu")


def main():
    # Configuration
    CSV_FILE = "travel_autocomplete_dataset_all_10000.csv"
    CLASSES_FILE = "classes.json"
    MODEL_NAME = "distilbert-base-uncased"
    OUTPUT_DIR = "bert_classifier_model"
    MAX_LENGTH = 128
    BATCH_SIZE = 32
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 5

    print("=" * 80)
    print("Training DistilBERT Classifier for Travel Autocomplete")
    print("=" * 80)
    print()

    # Check device
    device = get_device()
    print(f"Device: {device}")
    print()

    # Load and preprocess data
    print("Loading and preprocessing data...")
    train_df, val_df, test_df, class_to_id, id_to_class = load_and_preprocess_data(
        CSV_FILE, CLASSES_FILE, train_split=0.8, val_split=0.1
    )
    print()

    # Load tokenizer and model
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(class_to_id)
    )

    # Move model to device
    model = model.to(device)
    print(f"Model loaded and moved to {device}")
    print(f"Number of labels: {len(class_to_id)}")
    print()

    # Create datasets
    print("Creating datasets...")
    train_dataset = TravelQueryDataset(
        train_df["query"].tolist(),
        train_df["label_id"].tolist(),
        tokenizer,
        max_length=MAX_LENGTH,
    )

    val_dataset = TravelQueryDataset(
        val_df["query"].tolist(),
        val_df["label_id"].tolist(),
        tokenizer,
        max_length=MAX_LENGTH,
    )

    test_dataset = TravelQueryDataset(
        test_df["query"].tolist(),
        test_df["label_id"].tolist(),
        tokenizer,
        max_length=MAX_LENGTH,
    )
    print("Datasets created")
    print()

    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_steps=len(train_dataset) // (BATCH_SIZE * 10),  # 10% warmup
        logging_dir=f"{OUTPUT_DIR}/logs",
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        save_total_limit=2,
        report_to="none",  # Disable wandb/tensorboard
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Train
    print("Starting training...")
    print(f"Training for {NUM_EPOCHS} epochs")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print()

    train_result = trainer.train()

    print()
    print("Training completed!")
    print(f"Training loss: {train_result.training_loss:.4f}")
    print()

    # Evaluate on validation set
    print("Evaluating on validation set...")
    val_metrics = trainer.evaluate()
    print(f"Validation Accuracy: {val_metrics['eval_accuracy']:.4f}")
    print(f"Validation F1 (macro): {val_metrics['eval_f1_macro']:.4f}")
    print()

    # Evaluate on test set
    print("Evaluating on test set...")
    test_predictions = trainer.predict(test_dataset)
    test_pred_labels = np.argmax(test_predictions.predictions, axis=1)
    test_true_labels = test_predictions.label_ids

    # Classification report
    class_names = [id_to_class[i] for i in sorted(id_to_class.keys())]
    print("\nClassification Report:")
    print(
        classification_report(
            test_true_labels, test_pred_labels, target_names=class_names, digits=4
        )
    )

    # Confusion matrix (save to file)
    cm = confusion_matrix(test_true_labels, test_pred_labels)
    print(f"\nConfusion matrix shape: {cm.shape}")
    print("Confusion matrix saved to confusion_matrix.txt")
    with open(f"{OUTPUT_DIR}/confusion_matrix.txt", "w") as f:
        f.write("Confusion Matrix:\n")
        f.write(str(cm))
        f.write("\n\nClass names:\n")
        for i, name in enumerate(class_names):
            f.write(f"{i}: {name}\n")

    # Save model and tokenizer
    print(f"\nSaving model to {OUTPUT_DIR}...")
    trainer.save_model()
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Save class mappings
    with open(f"{OUTPUT_DIR}/class_to_id.json", "w") as f:
        json.dump(class_to_id, f, indent=2)

    with open(f"{OUTPUT_DIR}/id_to_class.json", "w") as f:
        json.dump(id_to_class, f, indent=2)

    print("Model saved successfully!")
    print()
    print("=" * 80)
    print("Training Complete!")
    print("=" * 80)
    print(f"Model saved to: {OUTPUT_DIR}/")
    print(f"Test Accuracy: {val_metrics.get('eval_accuracy', 0):.4f}")
    print(f"Test F1 (macro): {val_metrics.get('eval_f1_macro', 0):.4f}")


if __name__ == "__main__":
    main()
