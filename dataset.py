from torch.utils.data import Dataset
import torch
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from vocab import FlickrVocabulary
import pandas as pd
import os
import numpy as np

class FlickrLSTMDataset(Dataset):
    def __init__(self,
                 image_dir: str,
                 caption_csv_file: str,
                 vocab: FlickrVocabulary,
                 transform = ResNet50_Weights.DEFAULT.transforms(),
                 features_file: str = None):
        super().__init__()
        self.image_dir = image_dir
        self.caption_df = pd.read_csv(caption_csv_file)
        self.vocab = vocab
        self.transform = transform

        self.cnn = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.cnn = torch.nn.Sequential(*list(self.cnn.children())[:-1])  # 去掉最后的分类层
        self.cnn.eval()  # 冻结CNN

        if features_file is not None:
            features_dict = np.load(features_file, allow_pickle=True).item()
            # 转成{image_name: tensor}
            self.features = {k: torch.tensor(v) for k, v in features_dict.items()}
        else:
            self.features = None

    def __len__(self):
        return len(self.caption_df)
    
    def __getitem__(self, index):
        image_name = self.caption_df.iloc[index]['image']
        caption = self.caption_df.iloc[index]['caption']

        image_path = os.path.join(self.image_dir, image_name)

        if self.features is not None:
            image = self.features[image_name]
        else:
            image = Image.open(image_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            with torch.no_grad():
                image = self.cnn(image.unsqueeze(0)).squeeze()

        word_indices = [self.vocab.word2idx['<start>']]
        word_indices.extend(self.vocab.process_sentence(caption))
        word_indices.append(self.vocab.word2idx['<end>'])

        return image, torch.tensor(word_indices)
    
class FlickrDataset(Dataset):
    def __init__(self,
                 image_dir: str,
                 caption_csv_file: str,
                 vocab: FlickrVocabulary,
                 transform = ResNet50_Weights.DEFAULT.transforms()):
        super().__init__()
        self.image_dir = image_dir
        self.caption_df = pd.read_csv(caption_csv_file)
        self.vocab = vocab
        self.transform = transform

    def __len__(self):
        return len(self.caption_df)
    
    def __getitem__(self, index):
        image_name = self.caption_df.iloc[index]['image']
        caption = self.caption_df.iloc[index]['caption']

        image_path = os.path.join(self.image_dir, image_name)
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image)

        word_indices = [self.vocab.word2idx['<start>']]
        word_indices.extend(self.vocab.process_sentence(caption))
        word_indices.append(self.vocab.word2idx['<end>'])

        return image, torch.tensor(word_indices)