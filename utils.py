import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation

    import string

    text = example["text"]
    words = word_tokenize(text)
    detokenizer = TreebankWordDetokenizer()

    # probabilities
    p_typo = 0.17
    p_other = 0.1
    punctuations = list(".,!?")

    qwerty_neighbors = {
        "a": ["s", "q", "z"],
        "e": ["w", "r", "d"],
        "i": ["u", "o", "k"],
        "o": ["i", "p", "l"],
        "u": ["y", "i", "j"],
        "s": ["a", "d", "w", "x"],
        "n": ["b", "m", "h"],
        "r": ["e", "t", "f"],
        "t": ["r", "y", "g"],
        "l": ["k", "o"],
    }

    # random misspelling (low prob)
    new_words = []
    for word in words:
        if word.isalpha() and len(word) > 1 and random.random() < p_typo:
            idx = random.randint(0, len(word) - 1)
            ch = word[idx].lower()
            if ch in qwerty_neighbors:
                typo = random.choice(qwerty_neighbors[ch])
                word = word[:idx] + typo + word[idx + 1:]
        new_words.append(word)

    # reconstruct text
    text = detokenizer.detokenize(new_words)
    tokens = text.split()

    # random spacing and punctuation operations
    result_tokens = []
    skip_next = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]

        # random removal of space (merge with next token)
        if i < len(tokens) - 1 and random.random() < p_other:
            tok = tok + tokens[i + 1]
            skip_next = True

        # random insertion of punctuation + space
        elif random.random() < p_other:
            punct = random.choice(punctuations)
            tok = tok + punct + " "

        # random extra space between words
        elif random.random() < p_other:
            tok = tok + "  " 

        result_tokens.append(tok)

        i += 2 if skip_next else 1
        skip_next = False

    text = " ".join(result_tokens)

    # randomly remove punctuation and its following space
    chars = list(text)
    cleaned = []
    skip_space = False
    for j, ch in enumerate(chars):
        if skip_space:
            skip_space = False
            continue
        if (
            ch in punctuations
            and j + 1 < len(chars)
            and chars[j + 1] == " "
            and random.random() < p_other
        ):
            # skip both punctuation and next space
            skip_space = True
            continue
        cleaned.append(ch)

    example["text"] = "".join(cleaned).strip()

    ##### YOUR CODE ENDS HERE ######

    return example
