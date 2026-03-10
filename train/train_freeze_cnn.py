import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import FlickrLSTMDataset
from vocab import FlickrVocabulary
from model import ShowAndTellLSTM
from tqdm import tqdm
import os

# 超参数
batch_size = 32
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
learning_rate = 1e-4

num_epochs = 500

model_dir = './models/Adam/lr1e-4_no-label-smooth'
os.makedirs(model_dir, exist_ok=True)


def collate_fn(batch):
    # batch: list of (image_features, captions)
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
    save_file='./flickr8k/vocabulary.csv'
)

train_dataset = FlickrLSTMDataset(
    image_dir='./flickr8k/train',
    caption_csv_file='./flickr8k/train_captions.csv',
    vocab=vocabulary,
    features_file='./flickr8k/train_features.npy'
)
val_dataset = FlickrLSTMDataset(
    image_dir='./flickr8k/val',
    caption_csv_file='./flickr8k/val_captions.csv',
    vocab=vocabulary,
    features_file='./flickr8k/val_features.npy'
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
    model = ShowAndTellLSTM(
        vocab_size=5000,
        embed_dim=512,
        hidden_dim=512
    )
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best_val_loss = 1e9

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        passed_num = 0

        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for image_features, captions in pbar:
            image_features = image_features.to(device)
            captions = captions.to(device)

            # 计算损失
            # outputs: list of (batch, vocab_size), length = seq_len - 1
            # targets: (batch, seq_len - 1) (去掉了第一个<start>)
            outputs = model(image_features, captions)
            targets = captions[:, 1:]

            outputs_flatten = torch.stack(outputs, dim=1).reshape(-1, 5000)
            targets_flatten = targets.reshape(-1)

            loss = criterion(outputs_flatten, targets_flatten)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()
            passed_num += 1

            current_avg_loss = total_loss / passed_num

            pbar.set_postfix(avg_loss=f"{current_avg_loss:.4f}")
        
        avg_loss = total_loss / len(train_dataloader)
        print(f"Epoch {epoch + 1}, Loss: {avg_loss:.4f}")

        if (epoch + 1) % 1 == 0:
            model.eval()
            val_loss = 0
            
            with torch.no_grad():
                for image_features, captions in val_dataloader:
                    image_features = image_features.to(device)
                    captions = captions.to(device)

                    outputs = model(image_features, captions)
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
