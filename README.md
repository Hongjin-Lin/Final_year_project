# SEBiGAT

**Enhancing Social Media Rumor Detection with Graph Neural Network**

## Table of Contents

- [Environment Setup](#environment-setup)
- [Data Preparation](#data-preparation)
- [Experiment Steps](#experiment-steps)
- [Reproduction Command](#reproduction-command)
- [Project Structure](#project-structure)
- [Citation](#citation)

## Environment Setup

### Install Dependencies

```bash
pip install -r requirements.txt
```


### Main Dependencies

- PyTorch >= 2.0.0
- PyTorch Geometric >= 2.0.0
- Transformers
- Gensim >= 4.0.0
- NLTK >= 3.6
- Scikit-learn >= 1.0.0

## Data Preparation

### 1. Extract Dataset

Extract `Data.zip` to the `data/` directory in the project root:

```bash
unzip Data.zip -d data/
```

The expected directory structure after extraction:
```
data/
└── Weibo/
    ├── source/     # Raw data
    └── dataset/    # Processed dataset
```

## Experiment Steps

### Step 1: Train Word2Vec Model (Optional)

A pre-trained Word2Vec model is included in `word2vec_model/`. 

> If the model file does not exist, `main.py` will automatically train it during runtime.

### Step 2: Sentiment Feature Preprocessing

Add sentiment features to the data using XLM-RoBERTa:

```bash
python preprocess_sentiment.py --source_path data/Weibo/source --inplace
```

### Step 3: Run Experiment

Use the following command to reproduce the BiNodeGatedGATv2 experiment on the Weibo dataset:

```bash
python main.py --dataset Weibo --model BiNodeGatedGATv2 \
    --hidden 64 --lr 0.001 --dropout 0.4 --dropout2 0.2 \
    --weight_decay 1e-5 --batch_size 16 --split 721 \
    --concat_sentiment --sentiment_expand_dim 56 \
    --tddroprate 0.2 --budroprate 0.2 \
    --runs 5 --epochs 200 --patience 10
```

## Reproduction Command

### Hyperparameter Configuration (Paper Settings)

| Parameter | Value |
|-----------|-------|
| Hidden dimension | 64 |
| Number of GATv2 layers | 2 |
| Number of attention heads | 8 |
| Learning rate | 0.001 |
| Dropout rate (layer 1) | 0.4 |
| Dropout rate (layer 2) | 0.2 |
| DropEdge rate | 0.2 |
| Weight decay (L2) | 1e-5 |
| Batch size | 16 |
| Early stopping patience | 10 epochs |
| Optimizer | Adam |
| Sentiment projection dimension | 56 |
| Train/Val/Test split | 70%/20%/10% |

### Available Models

- `BiGCN` - Bi-directional GCN (baseline)
- `BiGATv2` - Bi-directional GATv2
- `NodeGatedGATv2` - Node-level gated GATv2
- `BiNodeGatedGATv2` - Bi-directional Node-gated GATv2 (proposed model)
- `BiSentimentGATv2` - Sentiment-guided GATv2

### Data Split Options

- `--split 721` - 70%/20%/10% (Train/Val/Test)
- `--split 622` - 60%/20%/20%
- `--split 802` - 5-fold cross validation

## Project Structure

```
SEBiGAT/
├── main.py                      # Main training script
├── preprocess_sentiment.py      # Sentiment feature preprocessing
├── requirements.txt.txt         # Dependencies
├── Final_dissertation.pdf       # Full thesis
├── Data.zip                     # Dataset archive
├── Main/
│   ├── dataset.py               # Dataset loading
│   ├── pargs.py                 # Argument parsing
│   ├── sort.py                  # Data splitting
│   ├── utils.py                 # Utility functions
│   └── word2vec.py              # Word2Vec training
├── model/
│   ├── pooling.py               # Graph pooling layers
│   ├── Weibo/
│   │   ├── BiGCN_Weibo.py       # BiGCN model
│   │   ├── GAT_Weibo.py         # GAT series models
│   │   ├── NodeGatedGATv2Conv.py
│   │   ├── EdgeGatedGATv2Conv.py
│   │   ├── SentimentGATv2Conv.py
│   │   └── RootAwareGATConv.py
│   └── Twitter/
│       └── BiGCN_Twitter.py
└── word2vec_model/
    └── w2v_Weibo_naive_20000_200.model  # Pre-trained Word2Vec
```
