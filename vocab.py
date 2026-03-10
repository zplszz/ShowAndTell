import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import string
from nltk.tokenize import word_tokenize

class FlickrVocabulary:
    def __init__(self,
                 size: int,
                 save_file: str = None):
        self.words = []
        self.word2idx = {}
        self.word_frequencies = []
        self.size = size
        if save_file is not None:
            self.load(save_file)

    def __len__(self):
        return len(self.words)

    def build(self, sentences):
        word_counts = {}
        for sentence in tqdm(sentences):
            for w in word_tokenize(sentence.lower()):
                word_counts[w] = word_counts.get(w, 0) + 1
        
        assert self.size - 1 <= len(word_counts.keys())

        self.words = ['<pad>', '<start>', '<end>', '<unk>']
        self.word2idx = {'<pad>': 0,
                         '<start>': 1,
                         '<end>': 2,
                         '<unk>': 3}
        self.word_frequencies = [1, 1, 1, 1]

        word_counts = sorted(list(word_counts.items()), key=lambda x : x[1], reverse=True)

        for idx in range(4, self.size):
            if idx - 4 >= len(word_counts):
                break
            word, frequency = word_counts[idx - 4]
            self.words.append(word)
            self.word2idx[word] = idx
            self.word_frequencies.append(frequency)

        self.word_frequencies = np.array(self.word_frequencies)

    def process_sentence(self, sentence):
        words = word_tokenize(sentence.lower())
        word_idxs = [self.word2idx[w] if w in self.word2idx else self.word2idx['<unk>']
                     for w in words]
        return word_idxs
    
    def get_sentence(self, idxs):
        words = [self.words[i] for i in idxs]
        # 找到 <end> 的位置
        if '<end>' in words:
            length = words.index('<end>')
        else:
            length = len(words)
        words = words[:length]
        sentence = "".join([" " + w if w not in string.punctuation \
                            else w for w in words]).strip()
        return sentence
    
    def save(self, save_file):
        data = pd.DataFrame({'word': self.words,
                             'index': list(range(self.size)),
                             'frequency': self.word_frequencies})
        data.to_csv(save_file)

    def load(self, save_file):
        assert os.path.exists(save_file)

        data = pd.read_csv(save_file)
        self.words = data['word'].values
        self.word2idx = {self.words[i]: i for i in range(self.size)}
        self.word_frequencies = data['frequency'].values

if __name__ == "__main__":
    train_df = pd.read_csv('./flickr8k/train_captions.csv')
    sentences = train_df['caption'].tolist()

    vocab = FlickrVocabulary(size=5000)
    vocab.build(sentences)

    save_path = './flickr8k/vocabulary.csv'
    vocab.save(save_path)
    print("saved vocab")