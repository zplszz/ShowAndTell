# Show and Tell 论文复现

这个仓库是我对论文 [Show and Tell: A Neural Image Caption Generator](https://arxiv.org/abs/1411.4555) 的一个复现版本。为了降低本地训练成本，我没有使用 COCO，而是改用了更小的 Flickr8k 数据集。

当前实现的大致配置如下：

- 图像编码器：`ResNet50`，默认使用 `ImageNet` 预训练权重
- 文本解码器：单层 `LSTM`
- 训练方式：两阶段训练
  - 第一阶段冻结 CNN，只训练 LSTM
  - 第二阶段解冻 CNN，对整模型做微调
- 评估指标：`BLEU-1/2/3/4`、`METEOR`、`CIDEr`

## 环境配置

建议使用 Python 3.10：

```bash
conda create -n ShowAndTell python=3.10
conda activate ShowAndTell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install tqdm nltk pandas pycocoevalcap pillow
python -c "import nltk; nltk.download('punkt')"
```

说明：

- `torch` / `torchvision` 的安装命令需要根据你自己的 CUDA 版本调整。
- `torchvision` 第一次加载 `ResNet50_Weights.DEFAULT` 时会自动下载预训练权重。
- 如果 `METEOR` 计算报错，通常还需要检查本机 `Java` 环境。

## 数据准备

本项目使用 Flickr8k 数据集，可以从这里下载图片和标注文件：

- [Flickr8k 下载链接](https://github.com/awsaf49/flickr-dataset/releases/tag/v1.0)

下载完成后，请将数据整理成下面的结构：

```text
ShowAndTellSelfMade/
├── README.md
├── extract_feature.py
├── train/
├── test/
└── flickr8k/
    ├── Images/
    ├── captions.txt
    └── dataset_spliter.py
```

注意：

- 目录名是 `Images`，不是 `Image`
- 标注文件名是 `captions.txt`，不是 `caption.txt`

### 划分训练集 / 验证集 / 测试集

`flickr8k/dataset_spliter.py` 会按照 `6000 / 1000 / 1000` 的方式划分数据，并复制出对应的图片文件夹。

在项目根目录执行：

```bash
cd flickr8k
python3 dataset_spliter.py
cd ..
```

运行完成后，`flickr8k/` 下会新增这些文件：

- `train/`
- `val/`
- `test/`
- `train_captions.csv`
- `val_captions.csv`
- `test_captions.csv`

### 构建词表

在项目根目录执行：

```bash
python3 vocab.py
```

运行完成后会生成：

- `flickr8k/vocabulary.csv`

## 训练流程

### 1. 冻结 CNN，只训练 LSTM

这一阶段的数据集类会直接读取缓存好的图像特征，因此需要先为 `train` 和 `val` 提取 ResNet50 特征：

```bash
python3 extract_feature.py --split train
python3 extract_feature.py --split val
```

运行完成后会生成：

- `flickr8k/train_features.npy`
- `flickr8k/val_features.npy`

然后开始训练：

```bash
python3 train/train_freeze_cnn.py
```

默认会把模型保存到：

- `models/Adam/lr1e-4_no-label-smooth/`

其中最佳权重文件为：

- `models/Adam/lr1e-4_no-label-smooth/best.pth`

### 2. 测试冻结 CNN 的模型

```bash
python3 test/test_freeze_cnn.py
```

这个脚本会：

- 输出若干张测试图片的生成 caption
- 打印第一步预测词的 top-k 概率
- 计算 `BLEU-1/2/3/4`、`METEOR` 和 `CIDEr`

### 3. 解冻 CNN，微调整个模型

```bash
python3 train/train_unfreeze_cnn.py
```

当前代码默认会从下面这个路径读取第一阶段训练得到的 LSTM 权重：

- `models/Adam/lr1e-4_no-label-smooth/best.pth`

微调后的模型默认保存在：

- `models/Fixed/unfreeze_cnn_sgd_lr1e-5_lstm_adam_lr1e-4_m095_d05/`

### 4. 测试微调后的模型

```bash
python3 test/test_unfreeze_cnn.py
```

## 目录说明

- `model.py`：模型定义，包括 `ResNet50` 编码器和 `LSTM` 解码器
- `dataset.py`：数据集读取逻辑
- `vocab.py`：词表构建与句子编码/解码
- `extract_feature.py`：为冻结 CNN 阶段提取并缓存图像特征
- `train/train_freeze_cnn.py`：冻结 CNN 训练
- `train/train_unfreeze_cnn.py`：解冻 CNN 微调
- `test/test_freeze_cnn.py`：冻结 CNN 模型测试
- `test/test_unfreeze_cnn.py`：微调模型测试

## 一些说明

- 训练和测试脚本里有一些超参数是直接写在代码里的，比如学习率、batch size、epoch 数和模型保存路径；如果你的机器配置不同，建议自行调整。
- 测试脚本目前默认使用 `CPU` 推理。如果你想改成 `GPU`，可以把脚本中的 `device` 改成 `cuda`。
- `dataset_spliter.py` 是复制图片到 `train/val/test` 目录，不是软链接，所以会额外占用一部分磁盘空间。

## 结果说明

我自己的实验里，冻结 CNN 之后就已经能生成比较像样的 caption；继续微调 CNN 后分数会进一步提升，但通常不会出现特别大的跃升。具体结果会受到随机种子、超参数和设备环境影响。
