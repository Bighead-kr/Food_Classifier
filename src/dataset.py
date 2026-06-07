"""
Food-101 Dataset 로딩 및 전처리
데이터 증강(augmentation) 포함
"""

import os
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


# ─────────────────────────────────────────────
# 클래스 이름 목록 (Food-101 공식 순서)
# ─────────────────────────────────────────────
FOOD101_CLASSES = [
    'apple_pie', 'baby_back_ribs', 'baklava', 'beef_carpaccio', 'beef_tartare',
    'beet_salad', 'beignets', 'bibimbap', 'bread_pudding', 'breakfast_burrito',
    'bruschetta', 'caesar_salad', 'cannoli', 'caprese_salad', 'carrot_cake',
    'ceviche', 'cheesecake', 'cheese_plate', 'chicken_curry', 'chicken_quesadilla',
    'chicken_wings', 'chocolate_cake', 'chocolate_mousse', 'churros', 'clam_chowder',
    'club_sandwich', 'crab_cakes', 'creme_brulee', 'croque_madame', 'cup_cakes',
    'deviled_eggs', 'donuts', 'dumplings', 'edamame', 'eggs_benedict',
    'escargots', 'falafel', 'filet_mignon', 'fish_and_chips', 'foie_gras',
    'french_fries', 'french_onion_soup', 'french_toast', 'fried_calamari', 'fried_rice',
    'frozen_yogurt', 'garlic_bread', 'gnocchi', 'greek_salad', 'grilled_cheese_sandwich',
    'grilled_salmon', 'guacamole', 'gyoza', 'hamburger', 'hot_and_sour_soup',
    'hot_dog', 'huevos_rancheros', 'hummus', 'ice_cream', 'lasagna',
    'lobster_bisque', 'lobster_roll_sandwich', 'macaroni_and_cheese', 'macarons', 'miso_soup',
    'mussels', 'nachos', 'omelette', 'onion_rings', 'oysters',
    'pad_thai', 'paella', 'pancakes', 'panna_cotta', 'peking_duck',
    'pho', 'pizza', 'pork_chop', 'poutine', 'prime_rib',
    'pulled_pork_sandwich', 'ramen', 'ravioli', 'red_velvet_cake', 'risotto',
    'samosa', 'sashimi', 'scallops', 'seaweed_salad', 'shrimp_and_grits',
    'spaghetti_bolognese', 'spaghetti_carbonara', 'spring_rolls', 'steak', 'strawberry_shortcake',
    'sushi', 'tacos', 'takoyaki', 'tiramisu', 'tuna_tartare', 'waffles'
]


# ─────────────────────────────────────────────
# Transform 정의
# ─────────────────────────────────────────────
def get_transforms(split='train', img_size=224):
    """
    split: 'train' | 'val' | 'test'
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet 통계 (픽셀 정규화용, pretrained 아님)
        std=[0.229, 0.224, 0.225]
    )

    if split == 'train':
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.3, hue=0.1),
            transforms.RandomRotation(degrees=20),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),  # Cutout 효과
        ])
    else:
        # val / test: 중앙 크롭만
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.15)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            normalize,
        ])


# ─────────────────────────────────────────────
# Dataset 클래스
# ─────────────────────────────────────────────
class Food101Dataset(Dataset):
    """
    Food-101 데이터셋

    디렉토리 구조 예시:
    food-101/
    ├── images/
    │   ├── apple_pie/
    │   │   ├── 1005649.jpg
    │   │   └── ...
    │   └── ...
    └── meta/
        ├── train.txt
        └── test.txt
    """

    def __init__(self, root_dir, split='train', transform=None, img_size=224):
        """
        Args:
            root_dir: food-101/ 폴더 경로
            split: 'train' 또는 'test'
            transform: torchvision transforms
            img_size: 이미지 크기
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform or get_transforms(split, img_size)
        self.class_to_idx = {cls: idx for idx, cls in enumerate(FOOD101_CLASSES)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        # meta/*.txt 파일에서 이미지 경로 로드
        meta_file = self.root_dir / 'meta' / f'{split}.txt'
        if not meta_file.exists():
            raise FileNotFoundError(f"Meta file not found: {meta_file}")

        with open(meta_file, 'r') as f:
            lines = f.read().strip().split('\n')

        self.samples = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            class_name = line.split('/')[0]
            img_path = self.root_dir / 'images' / f'{line}.jpg'
            if img_path.exists():
                label = self.class_to_idx[class_name]
                self.samples.append((str(img_path), label))

        print(f"[Dataset] {split}: {len(self.samples)} samples, "
              f"{len(self.class_to_idx)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            # 손상된 이미지 대비 fallback
            print(f"[Warning] Failed to load {img_path}: {e}")
            return torch.zeros(3, 224, 224), label

    def get_class_name(self, idx):
        return self.idx_to_class.get(idx, 'unknown')


# ─────────────────────────────────────────────
# DataLoader 팩토리
# ─────────────────────────────────────────────
def get_dataloaders(root_dir, batch_size=64, img_size=224,
                    num_workers=4, pin_memory=True):
    """
    학습/검증 DataLoader 반환

    Returns:
        train_loader, val_loader, class_names
    """
    train_dataset = Food101Dataset(root_dir, split='train', img_size=img_size)
    val_dataset   = Food101Dataset(root_dir, split='test',  img_size=img_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=True if num_workers > 0 else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=True if num_workers > 0 else False,
    )

    return train_loader, val_loader, FOOD101_CLASSES


if __name__ == "__main__":
    # 간단한 테스트
    import sys
    if len(sys.argv) > 1:
        root = sys.argv[1]
        train_loader, val_loader, classes = get_dataloaders(root, batch_size=4)
        imgs, labels = next(iter(train_loader))
        print(f"[Test] Batch shape: {imgs.shape}, Labels: {labels}")
        print(f"[Test] Classes (first 5): {classes[:5]}")
