#!/usr/bin/env python3
"""
Optimized inference script for BERT classifier.
Designed for low-latency inference with MPS acceleration.
"""

import torch
import json
import time
import numpy as np
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
from typing import List, Tuple, Dict
import argparse


def get_device():
    """Get the best available device (MPS > CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


class BERTClassifierInference:
    """Optimized BERT classifier for fast inference."""
    
    def __init__(self, model_dir: str = "model", max_length: int = 128):
        """
        Initialize the classifier.
        
        Args:
            model_dir: Directory containing the trained model
            max_length: Maximum sequence length
        """
        self.device = get_device()
        self.max_length = max_length
        
        print(f"Loading model from {model_dir}...")
        print(f"Device: {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_dir)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_dir)
        
        # Move to device
        self.model = self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        # Load class mappings
        with open(f"{model_dir}/id_to_class.json", "r") as f:
            self.id_to_class = json.load(f)
            # Convert string keys to int
            self.id_to_class = {int(k): v for k, v in self.id_to_class.items()}
        
        print(f"Model loaded. Number of classes: {len(self.id_to_class)}")
        
        # Warmup
        self._warmup()
    
    def _warmup(self):
        """Warmup the model to initialize MPS kernels."""
        print("Warming up model...")
        dummy_text = "book a flight"
        try:
            self.predict(dummy_text)
            self.predict(dummy_text)  # Run twice
            print("Warmup complete")
        except Exception as e:
            print(f"Warmup warning: {e}")
    
    def predict(self, query: str) -> Tuple[str, int, float]:
        """
        Predict class for a single query.
        
        Args:
            query: Input query string
            
        Returns:
            (class_name, class_id, confidence_score)
        """
        with torch.inference_mode():  # Faster than no_grad()
            # Tokenize
            encoding = self.tokenizer(
                query,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            # Predict
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # Get prediction
            probs = torch.softmax(logits, dim=-1)
            pred_id = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][pred_id].item()
            
            class_name = self.id_to_class[pred_id]
            
            return class_name, pred_id, confidence
    
    def predict_batch(self, queries: List[str]) -> List[Tuple[str, int, float]]:
        """
        Predict classes for a batch of queries (faster than individual predictions).
        
        Args:
            queries: List of query strings
            
        Returns:
            List of (class_name, class_id, confidence_score) tuples
        """
        with torch.inference_mode():
            # Tokenize batch
            encodings = self.tokenizer(
                queries,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            
            # Predict
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # Get predictions
            probs = torch.softmax(logits, dim=-1)
            pred_ids = torch.argmax(probs, dim=-1).cpu().numpy()
            confidences = torch.max(probs, dim=-1)[0].cpu().numpy()
            
            results = []
            for pred_id, confidence in zip(pred_ids, confidences):
                class_name = self.id_to_class[int(pred_id)]
                results.append((class_name, int(pred_id), float(confidence)))
            
            return results
    
    def benchmark_latency(self, queries: List[str], num_runs: int = 100):
        """
        Benchmark inference latency.
        
        Args:
            queries: List of test queries
            num_runs: Number of runs for averaging
        """
        print(f"\nBenchmarking latency ({num_runs} runs)...")
        
        # Single query latency
        single_latencies = []
        for _ in range(num_runs):
            query = queries[0] if queries else "book a flight"
            start = time.time()
            self.predict(query)
            latency_ms = (time.time() - start) * 1000
            single_latencies.append(latency_ms)
        
        avg_single = np.mean(single_latencies)
        std_single = np.std(single_latencies)
        p95_single = np.percentile(single_latencies, 95)
        p99_single = np.percentile(single_latencies, 99)
        
        print(f"\nSingle Query Latency:")
        print(f"  Mean: {avg_single:.2f}ms")
        print(f"  Std: {std_single:.2f}ms")
        print(f"  P95: {p95_single:.2f}ms")
        print(f"  P99: {p99_single:.2f}ms")
        
        # Batch latency (batch size 32)
        if len(queries) >= 32:
            batch_size = 32
            batch_queries = queries[:batch_size]
            
            batch_latencies = []
            for _ in range(num_runs // 10):  # Fewer runs for batch
                start = time.time()
                self.predict_batch(batch_queries)
                latency_ms = (time.time() - start) * 1000
                batch_latencies.append(latency_ms)
            
            avg_batch = np.mean(batch_latencies)
            per_query_batch = avg_batch / batch_size
            
            print(f"\nBatch Latency (batch_size={batch_size}):")
            print(f"  Total: {avg_batch:.2f}ms")
            print(f"  Per query: {per_query_batch:.2f}ms")
            print(f"  Speedup: {avg_single / per_query_batch:.2f}x")


def main():
    parser = argparse.ArgumentParser(description="BERT Classifier Inference")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="model",
        help="Directory containing the trained model"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Single query to classify"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run latency benchmark"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode"
    )
    
    args = parser.parse_args()
    
    # Initialize classifier
    classifier = BERTClassifierInference(model_dir=args.model_dir)
    
    if args.benchmark:
        # Test queries
        test_queries = [
            "book a flight",
            "flight from delhi",
            "flight from delhi to mumbai",
            "hotel in goa",
            "train from mumbai to pune",
            "holiday to paris"
        ]
        classifier.benchmark_latency(test_queries)
    
    elif args.query:
        # Single query
        start = time.time()
        class_name, class_id, confidence = classifier.predict(args.query)
        latency_ms = (time.time() - start) * 1000
        
        print(f"\nQuery: {args.query}")
        print(f"Predicted class: {class_name} (ID: {class_id})")
        print(f"Confidence: {confidence:.4f}")
        print(f"Latency: {latency_ms:.2f}ms")
    
    elif args.interactive:
        # Interactive mode
        print("\nInteractive mode (type 'quit' to exit)")
        print("=" * 80)
        
        while True:
            try:
                query = input("\nEnter query: ").strip()
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                if not query:
                    continue
                
                start = time.time()
                class_name, class_id, confidence = classifier.predict(query)
                latency_ms = (time.time() - start) * 1000
                
                print(f"Class: {class_name} (ID: {class_id})")
                print(f"Confidence: {confidence:.4f}")
                print(f"Latency: {latency_ms:.2f}ms")
            
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")
    
    else:
        # Default: show help
        parser.print_help()


if __name__ == "__main__":
    main()
