import os
import shutil
import pandas as pd

images_dir = "./Images"
output_dir = "./"

image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('.jpg')])
print(f"图片总量: {len(image_files)}")

df = pd.read_csv('./captions.txt')
df = df.dropna()  # 删除空caption
print(df.head())

# 过滤掉一个caption都没有的image
img_counts = df.groupby('image').size()
valid_images = set(img_counts[img_counts >= 1].index)
image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('.jpg') and f in valid_images])

train_files = image_files[:6000]
val_files = image_files[6000: 7000]
test_files = image_files[7000: 8000]

print(f"训练集: {len(train_files)}")
print(f"验证集: {len(val_files)}")
print(f"测试集: {len(test_files)}")

# 创建文件夹
for split in ['train', 'val', 'test']:
    os.makedirs(os.path.join(output_dir, split), exist_ok=True)

# 复制文件
for f in train_files:
    shutil.copy(os.path.join(images_dir, f), os.path.join(output_dir, 'train', f))
for f in val_files:
    shutil.copy(os.path.join(images_dir, f), os.path.join(output_dir, 'val', f))
for f in test_files:
    shutil.copy(os.path.join(images_dir, f), os.path.join(output_dir, 'test', f))

print("image split finished.")

train_files = set(train_files)
val_files = set(val_files)
test_files = set(test_files)

train_df = df[df['image'].isin(train_files)]
val_df = df[df['image'].isin(val_files)]
test_df = df[df['image'].isin(test_files)]

train_df.to_csv('./train_captions.csv', index=False)
val_df.to_csv('./val_captions.csv', index=False)
test_df.to_csv('./test_captions.csv', index=False)

print(f"训练captions: {len(train_df)}")
print(f"验证captions: {len(val_df)}")
print(f"测试captions: {len(test_df)}")