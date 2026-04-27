# -*- coding: utf-8 -*-
"""
Preprocess sentiment features for Weibo dataset using XLM-RoBERTa.

Usage:
    # 覆盖原文件
    python tools/preprocess_sentiment.py --source_path data/Weibo/source --inplace

    # 输出到新目录
    python tools/preprocess_sentiment.py --source_path data/Weibo/source --output_path data/Weibo-sentiment/source

Model: cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual
Outputs 3 sentiment classes: negative, neutral, positive
"""
import os

# Set HF mirror before importing transformers
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import json
import argparse
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_model(model_name, device):
    """Load tokenizer and model."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    return tokenizer, model


def get_sentiment_scores(text, tokenizer, model, device):
    """Get sentiment scores (negative, neutral, positive) for a text."""
    if not text or text.strip() == '':
        return [1/3, 1/3, 1/3]  # Neutral for empty text

    # Tokenize
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Get predictions
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)

    return probs[0].cpu().tolist()  # [negative, neutral, positive]


def process_file(filepath, output_path, tokenizer, model, device):
    """Process a single JSON file and add sentiment features."""
    # Load original data
    with open(filepath, 'r', encoding='utf-8') as f:
        post = json.load(f)

    # Skip if already has sentiment
    if 'sentiment' in post['source']:
        return post, False

    # Get sentiment for source
    source_sentiment = get_sentiment_scores(
        post['source']['content'], tokenizer, model, device
    )
    post['source']['sentiment'] = source_sentiment

    # Get sentiment for each comment
    for comment in post['comment']:
        comment_sentiment = get_sentiment_scores(
            comment['content'], tokenizer, model, device
        )
        comment['sentiment'] = comment_sentiment

    # Save to output path
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(post, f, ensure_ascii=False, indent=2)

    return post, True


def main():
    parser = argparse.ArgumentParser(description='Preprocess sentiment features for Weibo dataset')
    parser.add_argument('--source_path', type=str, required=True,
                        help='Path to source JSON files')
    parser.add_argument('--output_path', type=str, default=None,
                        help='Path to save processed JSON files (default: overwrite source)')
    parser.add_argument('--inplace', action='store_true',
                        help='Overwrite source files with sentiment features')
    parser.add_argument('--model_name', type=str,
                        default='cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual',
                        help='HuggingFace model name')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use (cuda:0, cpu)')
    args = parser.parse_args()

    # Determine output path
    if args.inplace or args.output_path is None:
        output_path = args.source_path
        print(f"Mode: Overwrite source files at {output_path}")
    else:
        output_path = args.output_path
        print(f"Mode: Save to new directory {output_path}")

    # Setup device
    if args.device.startswith('cuda') and torch.cuda.is_available():
        device = torch.device(args.device)
        print(f"Using device: {device}")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    # Load model
    print(f"Loading model: {args.model_name}")
    tokenizer, model = load_model(args.model_name, device)
    print("Model loaded successfully")

    # Get all files
    files = [f for f in os.listdir(args.source_path) if f.endswith('.json')]
    print(f"Found {len(files)} files to process")

    # Process files
    os.makedirs(output_path, exist_ok=True)

    processed_count = 0
    skipped_count = 0
    for filename in tqdm(files, desc="Processing"):
        filepath = os.path.join(args.source_path, filename)
        output_filepath = os.path.join(output_path, filename)
        try:
            _, was_processed = process_file(filepath, output_filepath, tokenizer, model, device)
            if was_processed:
                processed_count += 1
            else:
                skipped_count += 1
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue

    print(f"\nDone! Processed: {processed_count}, Skipped (already has sentiment): {skipped_count}")
    print(f"Files saved to: {output_path}")


if __name__ == '__main__':
    main()
