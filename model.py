import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class ShowAndTellCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.cnn = nn.Sequential(*list(self.cnn.children())[:-1])

    def forward(self, image):
        return self.cnn(image).flatten(1)

class ShowAndTellLSTM(nn.Module):
    def __init__(self, 
                 vocab_size: int,
                 embed_dim: int = 512,
                 hidden_dim: int = 512):
        super().__init__()

        # Embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # LSTM
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

        # 图像特征
        self.img_encoder = nn.Linear(2048, hidden_dim)

        # Output
        self.fc = nn.Linear(hidden_dim, vocab_size)

        # Dropout
        self.emb_dropout = nn.Dropout(0.5)
        self.out_dropout = nn.Dropout(0.5)

    def forward(self,
                image_features: torch.tensor,
                captions: torch.tensor):
        # captions: (batch, seq_len)
        # image_features: (batch, 2048)

        batch_size = captions.shape[0]
        seq_len = captions.shape[1]

        # 初始化LSTM隐藏层
        h = self.img_encoder(image_features).unsqueeze(0)  # (batch, hidden_dim)
        c = torch.zeros_like(h)  # (batch, hidden_dim)

        # Caption转词向量
        # Input: 去掉最后一个
        # Target: 去掉第一个
        embeddings = self.embedding(captions[:, :-1])  # (batch, seq_len - 1, embed_dim)
        embeddings = self.emb_dropout(embeddings)

        # 逐时间点处理
        outputs = []
        for t in range(seq_len - 1):
            output, (h, c) = self.lstm(embeddings[:, t: t + 1], (h, c))  # (batch, 1, hidden_dim)
            output = self.fc(self.out_dropout(output.squeeze(1)))  # (batch, vocab_size)
            outputs.append(output)
        
        # outputs: list of (batch, vocab_size), length = seq_len - 1
        return outputs
    
class ShowAndTellModel(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 embed_dim: int = 512,
                 hidden_dim: int = 512,
                 lstm_pretrained_file: str = None,
                 device: str = 'cpu'):
        super().__init__()

        # CNN
        self.cnn = ShowAndTellCNN()

        # LSTM
        self.lstm = ShowAndTellLSTM(vocab_size, embed_dim, hidden_dim)
        if lstm_pretrained_file is not None:
            state_dict = torch.load(lstm_pretrained_file, map_location=device)
            self.lstm.load_state_dict(state_dict)

    def forward(self, image, captions):
        image_feature = self.cnn(image)
        outputs = self.lstm(image_feature, captions)
        return outputs