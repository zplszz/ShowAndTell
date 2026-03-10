import os
import sys

import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset import FlickrDataset
from vocab import FlickrVocabulary
from model import ShowAndTellModel

# 超参数
batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
learning_rate_cnn = 1e-5
learning_rate_lstm = 1e-4

num_epochs = 500

model_dir = os.path.join(PROJECT_ROOT, 'models/Fixed/unfreeze_cnn_sgd_lr1e-5_lstm_adam_lr1e-4_m095_d05')
lstm_pretrained_file = os.path.join(PROJECT_ROOT, 'models/Adam/lr1e-4_no-label-smooth/best.pth')
os.makedirs(model_dir, exist_ok=True)

def collate_fn(batch):
    images = []
    captions = []

    for img, cap in batch:
        images.append(img)
        captions.append(cap)

    images = torch.stack(images)
    captions_padded = nn.utils.rnn.pad_sequence(captions, batch_first=True, padding_value=0)

    return images, captions_padded

vocabulary = FlickrVocabulary(
    size=5000,
    save_file=os.path.join(PROJECT_ROOT, 'flickr8k/vocabulary.csv')
)

train_dataset = FlickrDataset(
    image_dir=os.path.join(PROJECT_ROOT, 'flickr8k/train'),
    caption_csv_file=os.path.join(PROJECT_ROOT, 'flickr8k/train_captions.csv'),
    vocab=vocabulary
)

val_dataset = FlickrDataset(
    image_dir=os.path.join(PROJECT_ROOT, 'flickr8k/val'),
    caption_csv_file=os.path.join(PROJECT_ROOT, 'flickr8k/val_captions.csv'),
    vocab=vocabulary
)

train_dataloader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=8,
    collate_fn=collate_fn
)

val_dataloader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    num_workers=8,
    shuffle=False,
    collate_fn=collate_fn
)

def train():
    model = ShowAndTellModel(
        vocab_size=5000,
        embed_dim=512,
        hidden_dim=512,
        lstm_pretrained_file=lstm_pretrained_file,
        device=device
    )
    model = model.to(device)

    # optimizer = optim.SGD(
    #     [
    #         {'params': model.lstm.parameters(), 'lr': learning_rate_lstm, 'momentum': 0.9},
    #         {'params': model.cnn.parameters(), 'lr': learning_rate_cnn},
    #     ]
    # )

    optimizer_cnn = optim.SGD(model.cnn.parameters(), lr=learning_rate_cnn, momentum=0.95)
    optimizer_lstm = optim.Adam(model.lstm.parameters(), lr=learning_rate_lstm)

    # for i, g in enumerate(optimizer.param_groups):
    #     n_tensors = len(g['params'])
    #     n_scalars = sum(p.numel() for p in g['params'])
    #     print(f"group {i}: lr={g['lr']}, tensors={n_tensors}, scalars={n_scalars}")



    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best_val_loss = 1e9

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        passed_num = 0

        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for image, captions in pbar:
            image = image.to(device)
            captions = captions.to(device)

            # 计算损失
            # outputs: list of (batch, vocab_size), length = seq_len - 1
            # targets: (batch, seq_len - 1) (去掉了第一个<start>)
            outputs = model(image, captions)
            targets = captions[:, 1:]

            outputs_flatten = torch.stack(outputs, dim=1).reshape(-1, 5000)
            targets_flatten = targets.reshape(-1)

            loss = criterion(outputs_flatten, targets_flatten)

            # optimizer.zero_grad()
            optimizer_cnn.zero_grad()
            optimizer_lstm.zero_grad()

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)

            # optimizer.step()
            optimizer_cnn.step()
            optimizer_lstm.step()

            total_loss += loss.item()
            passed_num += 1

            current_avg_loss = total_loss / passed_num

            pbar.set_postfix(avg_loss=f"{current_avg_loss:.4f}")
        
        avg_loss = total_loss / len(train_dataloader)
        print(f"Epoch {epoch + 1}, Loss: {avg_loss:.4f}")

        if (epoch + 1) % 2 == 0:
            model.eval()
            val_loss = 0
            
            with torch.no_grad():
                for image, captions in val_dataloader:
                    image = image.to(device)
                    captions = captions.to(device)

                    outputs = model(image, captions)
                    targets = captions[:, 1:]

                    outputs_flatten = torch.stack(outputs, dim=1).reshape(-1, 5000)
                    targets_flatten = targets.reshape(-1)

                    loss = criterion(outputs_flatten, targets_flatten)

                    val_loss += loss.item()
            
            avg_val_loss = val_loss / len(val_dataloader)
            print(f"Epoch {epoch + 1}, Val Loss: {avg_val_loss:.4f}")
            torch.save(model.state_dict(), model_dir + f"/model_epoch_{epoch + 1}.pth")
            if avg_val_loss < best_val_loss:
                torch.save(model.state_dict(), model_dir + "/best.pth")
                print("Save this val to best.pth")
                best_val_loss = avg_val_loss
            model.train()


if __name__ == '__main__':
    train()
