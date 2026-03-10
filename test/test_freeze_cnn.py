import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from model import ShowAndTellLSTM
from dataset import FlickrLSTMDataset
from vocab import FlickrVocabulary
from collections import defaultdict
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.cider.cider import Cider

device = torch.device('cpu')
model_dir = os.path.join(PROJECT_ROOT, 'models/Adam/lr1e-4_no-label-smooth')

def generate_caption(
    model,
    image_features,
    vocab,
    beam_size: int = 5,
    max_len: int = 30,
    alpha: float = 0.7,
    device: str = 'cpu'
):
    model.eval()
    start_id = vocab.word2idx["<start>"]
    end_id = vocab.word2idx["<end>"]

    def score_fn(log_prob, token_len):
        # token_len包含<start>，减去1
        length = max(1, token_len - 1)
        return log_prob / (length ** alpha)
    
    with torch.no_grad():
        image_features = image_features.to(device)

        h0 = model.img_encoder(image_features.unsqueeze(0)).unsqueeze(0)  # (1, 1, H)
        c0 = torch.zeros_like(h0)

        # beam: (tokens, log_prob, h, c, ended)
        beams = [([start_id], 0.0, h0, c0, False)]

        for _ in range(max_len):
            candidates = []

            for tokens, log_prob, h, c, ended in beams:
                if ended:
                    candidates.append((tokens, log_prob, h, c, ended))
                    continue

                cur = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)  # (1, 1)
                emb = model.embedding(cur)
                out, (h_new, c_new) = model.lstm(emb, (h, c))
                logits = model.fc(out.squeeze(1))  # (1, V)

                # <start> again is banned
                logits[0, start_id] = -1e9

                log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)  # (V)
                top_logp, top_idx = torch.topk(log_probs, beam_size)

                for lp, idx in zip(top_logp.tolist(), top_idx.tolist()):
                    new_tokens = tokens + [idx]
                    new_log_prob = log_prob + lp
                    new_ended = (idx == end_id)

                    # clone避免多个候选共享同一状态引用
                    candidates.append((
                        new_tokens,
                        new_log_prob,
                        h_new.clone(),
                        c_new.clone(),
                        new_ended
                    ))

            # 留下分数最高的beam_size个
            candidates.sort(key=lambda x : score_fn(x[1], len(x[0])), reverse=True)
            beams = candidates[:beam_size]

            if all(b[4] for b in beams):
                break

        finished = [b for b in beams if b[4]]
        best = max(finished if finished else beams, key=lambda x: score_fn(x[1], len(x[0])))
        best_tokens = best[0]

        # 去掉<start>，get_sentence会在<end>处截断
        return vocab.get_sentence(best_tokens[1:])



# def generate_caption(model, image_features, vocab, max_len=20):
#     model.eval()
#     image_features = image_features.to(device)
    
#     # 用图像特征初始化 LSTM 状态
#     h = model.img_encoder(image_features.unsqueeze(0)).unsqueeze(0)  # (1, 1, hidden)
#     c = torch.zeros_like(h)
    
#     # 第一个词是 <start>
#     current_word = torch.tensor([vocab.word2idx['<start>']], dtype=torch.long, device=device)
    
#     generated = []
    
#     with torch.no_grad():
#         for _ in range(max_len):
#             # 嵌入当前词
#             emb = model.embedding(current_word.unsqueeze(0))  # (1, 1, embed_dim)
            
#             # LSTM 前向
#             output, (h, c) = model.lstm(emb, (h, c))
            
#             # 预测下一个词
#             output = model.fc(output.squeeze(1))  # (1, vocab_size)
#             next_word = output.argmax(1).item()
            
#             generated.append(next_word)
            
#             # 如果是 <end>，停止
#             if next_word == vocab.word2idx['<end>']:
#                 break
            
#             # 继续用预测的词作为输入
#             current_word = torch.tensor([next_word], dtype=torch.long, device=device)
    
#     # 解码成句子
#     return vocab.get_sentence(generated)

def evaluate_bleu(
    model,
    test_dataset,
    vocab,
    beam_size: int = 5,
    max_len: int = 30,
    alpha: float = 0.7,
    device: str = 'cpu'
):
    refs_map = defaultdict(list)
    for _, row in test_dataset.caption_df.iterrows():
        img = row['image']
        cap = str(row['caption']).lower()
        refs_map[img].append(word_tokenize(cap))

    references = []  # List[List[List[str]]]
    hypotheses = []  # List[List[str]]

    seen = set()
    for idx, row in test_dataset.caption_df.iterrows():
        img = row['image']
        if img in seen:
            continue
        seen.add(img)

        image_feature, _ = test_dataset[idx]
        pred_sent = generate_caption(
            model, image_feature, vocab,
            beam_size, max_len, alpha, device
        )

        hyp_tokens = word_tokenize(pred_sent)
        if len(hyp_tokens) == 0:
            hyp_tokens = ['<empty>']
        
        hypotheses.append(hyp_tokens)
        references.append(refs_map[img])

    smooth = SmoothingFunction().method1
    bleu1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=smooth)
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    bleu3 = corpus_bleu(references, hypotheses, weights=(1/3, 1/3, 1/3, 0), smoothing_function=smooth)
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    return {
        "BLEU-1": bleu1,
        "BLEU-2": bleu2,
        "BLEU-3": bleu3,
        "BLEU-4": bleu4
    }

def evaluate_meteor_cider(
    model,
    test_dataset,
    vocab,
    beam_size: int = 5,
    max_len: int = 30,
    alpha: float = 0.7,
    device: str = 'cpu'
):
    refs_by_img = defaultdict(list)
    first_idx_by_img = {}

    for idx, row in test_dataset.caption_df.iterrows():
        img = row['image']
        cap = str(row['caption']).strip().lower()
        refs_by_img[img].append(cap)
        if img not in first_idx_by_img:
            first_idx_by_img[img] = idx

    gts = {}  # {sample_id: [ref1, ref2, ...]}
    res = {}  # {sample_id: [hyp]}

    for sid, (img, refs) in enumerate(refs_by_img.items()):
        image_feature, _ = test_dataset[first_idx_by_img[img]]
        pred = generate_caption(
            model, image_feature, vocab,
            beam_size=beam_size, max_len=max_len, alpha=alpha, device=device
        ).strip().lower()

        if pred == "":
            pred = '<empty>'

        gts[sid] = refs
        res[sid] = [pred]

    meteor, _ = Meteor().compute_score(gts, res)
    cider, _ = Cider().compute_score(gts, res)

    return {"METEOR": meteor, "CIDEr": cider}

def evaluate(
    model,
    test_dataset,
    vocab,
    beam_size: int = 5,
    max_len: int = 30,
    alpha: float = 0.7,
    device: str = 'cpu'
):
    scores = evaluate_bleu(model, test_dataset, vocab, beam_size, max_len, alpha, device)
    mc_scores = evaluate_meteor_cider(model, test_dataset, vocab, beam_size, max_len, alpha, device)
    mc_scores['CIDEr'] = float(mc_scores['CIDEr'])
    print("BLEU:", {k: round(v, 4) for k, v in scores.items()})
    print("METEOR/CIDEr:", {k: round(v, 4) for k, v in mc_scores.items()})

model = ShowAndTellLSTM(
    vocab_size=5000
).to(device)
model.load_state_dict(torch.load(os.path.join(model_dir, 'best.pth'), map_location=device))
model.eval()

vocabulary = FlickrVocabulary(
    size=5000,
    save_file='./flickr8k/vocabulary.csv'
)

test_dataset = FlickrLSTMDataset(
    image_dir='./flickr8k/test',
    caption_csv_file='./flickr8k/test_captions.csv',
    vocab=vocabulary
)

for i in range(0, 25, 5):
    print(f"Data {i / 5 + 1}")
    image_feature, caption = test_dataset[i]
    sentence = generate_caption(model, image_feature, vocabulary, beam_size=5, max_len=30, alpha=0.7, device=device)
    print(f"生成caption: {sentence}")
    print("真实caption:", vocabulary.get_sentence(caption.tolist()[1:]))

    # 看看模型输出的概率分布
    model.eval()
    with torch.no_grad():
        h = model.img_encoder(image_feature.unsqueeze(0)).unsqueeze(0)
        c = torch.zeros_like(h)
        current_word = torch.tensor([vocabulary.word2idx['<start>']])
        
        emb = model.embedding(current_word.unsqueeze(0)).to(device)
        output, (h, c) = model.lstm(emb, (h, c))
        output = model.fc(output.squeeze(1))
        
        print("第一个词的预测概率 top5:", output.softmax(1).topk(5))

    print("\n")

evaluate(model, test_dataset, vocabulary)
