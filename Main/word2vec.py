# -*- coding: utf-8 -*-
import os
import os.path as osp
import json
import random
import torch
from gensim.models import Word2Vec
from Main.utils import word_tokenizer


class Embedding:
    """Word2Vec embedding class for sentence encoding."""

    def __init__(self, w2v_path, lang, tokenize_mode):
        self.w2v_path = w2v_path
        self.lang = lang
        self.tokenize_mode = tokenize_mode
        self.idx2word = []
        self.word2idx = {}
        self.embedding_matrix = self.make_embedding()

    def add_embedding(self, word):
        """Add a new word with random embedding."""
        vector = torch.empty(1, self.embedding_dim)
        torch.nn.init.uniform_(vector)
        self.word2idx[word] = len(self.word2idx)
        self.idx2word.append(word)
        self.embedding_matrix = torch.cat([self.embedding_matrix, vector], 0)

    def make_embedding(self):
        """Load Word2Vec model and create embedding matrix."""
        self.embedding_matrix = []
        self.embedding = Word2Vec.load(self.w2v_path)
        self.embedding_dim = self.embedding.vector_size
        for i, word in enumerate(self.embedding.wv.key_to_index):
            self.word2idx[word] = len(self.word2idx)
            self.idx2word.append(word)
            self.embedding_matrix.append(self.embedding.wv.get_vector(word, norm=True))
        self.embedding_matrix = torch.tensor(self.embedding_matrix)
        self.add_embedding("<UNK>")
        print("total words: {}".format(len(self.embedding_matrix)))
        return self.embedding_matrix

    def sentence_word2idx(self, sen):
        """Convert sentence to word indices."""
        sentence_idx = []
        for word in word_tokenizer(sen, self.lang, self.tokenize_mode):
            if word in self.word2idx.keys():
                sentence_idx.append(self.word2idx[word])
            else:
                sentence_idx.append(self.word2idx["<UNK>"])
        return sentence_idx

    def get_word_embedding(self, sen):
        """Get word embeddings for a sentence."""
        sentence_idx = self.sentence_word2idx(sen)
        word_embedding = self.embedding_matrix[sentence_idx]
        return word_embedding

    def get_sentence_embedding(self, sen):
        """Get sentence embedding by summing word embeddings."""
        word_embedding = self.get_word_embedding(sen)
        sen_embedding = torch.sum(word_embedding, dim=0)
        return sen_embedding

    def labels_to_tensor(self, y):
        """Convert labels to tensor."""
        y = [int(label) for label in y]
        return torch.LongTensor(y)


def collect_sentences(label_source_path, unlabel_dataset_path, unsup_train_size, lang, tokenize_mode):
    """Collect sentences for Word2Vec training."""
    unlabel_path = osp.join(unlabel_dataset_path, 'raw')
    sentences = collect_label_sentences(label_source_path) + collect_unlabel_sentences(unlabel_path, unsup_train_size)
    sentences = [word_tokenizer(sentence, lang=lang, mode=tokenize_mode) for sentence in sentences]
    return sentences


def collect_label_sentences(path):
    """Collect sentences from labeled data."""
    sentences = []
    for filename in os.listdir(path):
        filepath = osp.join(path, filename)
        post = json.load(open(filepath, 'r', encoding='utf-8'))
        sentences.append(post['source']['content'])
        for comment in post['comment']:
            sentences.append(comment['content'])
    return sentences


def collect_unlabel_sentences(path, unsup_train_size):
    """Collect sentences from unlabeled data."""
    sentences = []
    if not os.path.exists(path):
        return sentences
    filenames = os.listdir(path)
    random.shuffle(filenames)
    for i, filename in enumerate(filenames):
        if i == unsup_train_size:
            break
        filepath = osp.join(path, filename)
        post = json.load(open(filepath, 'r', encoding='utf-8'))
        sentences.append(post['source']['content'])
        for comment in post['comment']:
            sentences.append(comment['content'])
    return sentences


def train_word2vec(sentences, vector_size):
    """Train Word2Vec model."""
    model = Word2Vec(sentences, vector_size=vector_size, window=5, min_count=5, workers=12, epochs=30, sg=1)
    return model
