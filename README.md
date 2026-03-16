# Noise-Resilient Sentiment Analysis

## Overview

This project builds a sentiment classification pipeline designed to remain reliable under noisy, real-world text conditions. The model is fine-tuned on the IMDB dataset using a transformer architecture and evaluated under both clean and synthetically perturbed inputs.

The central objective is robustness: I simulate realistic user-generated noise such as typos, spacing inconsistencies, and punctuation errors during training and evaluation. This allows the model to generalize beyond clean benchmark datasets and perform more consistently on imperfect inputs commonly seen in production settings.

## Key Contributions

- Fine-tuned a BERT-based sentiment classifier for binary sequence classification on IMDB.
- Designed a custom augmentation pipeline to simulate realistic typing and formatting noise (QWERTY typos, spacing errors, punctuation edits).
- Improved robustness to noisy inputs: accuracy increased from 0.88168 to ~0.904 on transformed test data after augmentation.
- Maintained strong performance on clean data with only a minor accuracy drop (0.93168 → 0.92736).

## Approach

### Model

Fine-tuned `bert-base-cased` for binary sentiment classification using the HuggingFace training pipeline.

### Noise Augmentation Strategy

The augmentation process mimics common human input errors:

- Keyboard-adjacent typos using a QWERTY neighbor map
- Word merges and irregular spacing
- Random punctuation insertion and removal

These transformations encourage the model to rely more on semantic and contextual patterns rather than surface-level tokens.

### Tech Stack

Python, PyTorch, HuggingFace Transformers, Datasets, NumPy, NLTK

## Usage

### Train

```bash
cd part1
python main.py --train_augmented
```

### Evaluate

```bash
cd part1
python main.py --eval_transformed --model_dir ./out
```

## Project Structure

- `part1/main.py` — training, evaluation, and optimization workflow
- `part1/utils.py` — noise transformation pipeline
- `part1/requirements.txt` — dependencies

## Takeaway

Training with structured noise exposure improves model robustness while preserving baseline accuracy. The results suggest targeted augmentation can act as an effective regularization strategy for NLP systems deployed in noisy, real-world environments.
