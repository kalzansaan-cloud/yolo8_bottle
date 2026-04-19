import os
import shutil
import random

# Пути к папкам
train_images_dir = 'dataset/train/images'
train_labels_dir = 'dataset/train/labels'
val_images_dir = 'dataset/validation/images'
val_labels_dir = 'dataset/validation/labels'

# Создаем папки для валидации, если они не существуют
os.makedirs(val_images_dir, exist_ok=True)
os.makedirs(val_labels_dir, exist_ok=True)

# Получаем список изображений в train
images = [f for f in os.listdir(train_images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

# Вычисляем 15% от общего количества изображений
num_val = int(0.15 * len(images))

# Выбираем случайные изображения для валидации
val_images = random.sample(images, num_val)

# Перемещаем выбранные изображения и соответствующие метки
for img in val_images:
    # Перемещаем изображение
    shutil.move(os.path.join(train_images_dir, img), os.path.join(val_images_dir, img))
    
    # Определяем имя метки (заменяем расширение на .txt)
    label = os.path.splitext(img)[0] + '.txt'
    
    # Проверяем, существует ли метка
    label_path = os.path.join(train_labels_dir, label)
    if os.path.exists(label_path):
        shutil.move(label_path, os.path.join(val_labels_dir, label))
    else:
        print(f"Warning: Label file {label} not found for image {img}")

print(f"Перемещено {len(val_images)} изображений и соответствующих меток в папку валидации.")