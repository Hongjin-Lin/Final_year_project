# -*- coding: utf-8 -*-
import json
import os
import shutil
import jieba
import nltk

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

from nltk.tokenize import MWETokenizer

mwe_tokenizer = MWETokenizer([('<', '@', 'user', '>'), ('<', 'url', '>')], separator='')


def word_tokenizer(sentence, lang='en', mode='naive'):
    """Tokenize sentence based on language and mode."""
    if lang == 'en':
        if mode == 'nltk':
            return mwe_tokenizer.tokenize(nltk.word_tokenize(sentence))
        elif mode == 'naive':
            return sentence.split()
    if lang == 'ch':
        if mode == 'jieba':
            return jieba.lcut(sentence)
        elif mode == 'naive':
            return sentence


def write_json(dict_data, path):
    """Write dictionary to JSON file."""
    with open(path, 'w', encoding='utf-8') as file_obj:
        json.dump(dict_data, file_obj, indent=4, ensure_ascii=False)


def write_post(post_list, path):
    """Write post list to directory."""
    for post in post_list:
        write_json(post[1], os.path.join(path, f'{post[0]}.json'))


def write_log(log, content):
    """Write content to log file."""
    log.write(f'{content}\n')
    log.flush()


def dataset_makedirs(dataset_path):
    """Create dataset directory structure with train/val/test splits."""
    train_path = os.path.join(dataset_path, 'train', 'raw')
    val_path = os.path.join(dataset_path, 'val', 'raw')
    test_path = os.path.join(dataset_path, 'test', 'raw')

    if os.path.exists(dataset_path):
        shutil.rmtree(dataset_path)
    os.makedirs(train_path)
    os.makedirs(val_path)
    os.makedirs(test_path)
    # Don't create processed directories - let PyG InMemoryDataset handle them

    return train_path, val_path, test_path


def create_log_dict_sup(args):
    """Create log dictionary for supervised training."""
    log_dict = {}
    log_dict['dataset'] = args.dataset
    log_dict['word_embedding'] = args.word_embedding
    log_dict['tokenize_mode'] = args.tokenize_mode
    log_dict['vector_size'] = args.vector_size

    log_dict['runs'] = args.runs
    log_dict['batch_size'] = args.batch_size
    log_dict['hidden'] = args.hidden
    log_dict['dropout'] = args.dropout

    log_dict['lr'] = args.lr
    log_dict['epochs'] = args.epochs
    log_dict['weight_decay'] = args.weight_decay
    log_dict['patience'] = args.patience

    log_dict['tddroprate'] = args.tddroprate
    log_dict['budroprate'] = args.budroprate

    log_dict['split'] = args.split
    log_dict['k'] = args.k

    log_dict['record'] = []
    return log_dict
