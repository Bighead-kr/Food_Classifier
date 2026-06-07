"""
Food-101 모델 학습 스크립트
Colab 또는 로컬에서 직접 실행 가능
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

# 프로젝트 루트를 sys.path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import get_model
from src.dataset import get_dataloaders


# ─────────────────────────────────────────────
# 학습 설정
# ─────────────────────────────────────────────
DEFAULT_CONFIG = {
    'data_dir':    './food-101',
    'save_dir':    './models',
    'batch_size':  64,
    'img_size':    224,
    'num_epochs':  50,
    'lr':          0.1,          # SGD + cosine: 높은 초기 lr 권장
    'momentum':    0.9,
    'weight_decay': 1e-4,
    'num_workers': 4,
    'num_classes': 101,
    'dropout':     0.4,
    'patience':    10,           # Early stopping patience
    'warmup_epochs': 5,
    'label_smoothing': 0.1,
    'mixup_alpha': 0.2,          # Mixup augmentation
}


# ─────────────────────────────────────────────
# Mixup augmentation
# ─────────────────────────────────────────────
def mixup_data(x, y, alpha=0.2, device='cpu'):
    """Mixup: 두 샘플을 비율 λ로 혼합"""
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
    else:
        lam = 1.0
    batch_size = x.size(0)
    idx = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ─────────────────────────────────────────────
# 학습 한 에폭
# ─────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, scaler, device, config):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device, non_blocking=True), \
                         labels.to(device, non_blocking=True)

        # Mixup
        if config['mixup_alpha'] > 0:
            images, y_a, y_b, lam = mixup_data(
                images, labels, config['mixup_alpha'], device)

        optimizer.zero_grad(set_to_none=True)

        with autocast():  # Mixed precision
            outputs = model(images)
            if config['mixup_alpha'] > 0:
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        # Mixup의 경우 정확도는 y_a 기준으로만 계산
        if config['mixup_alpha'] > 0:
            total_correct += predicted.eq(y_a).sum().item()
        else:
            total_correct += predicted.eq(labels).sum().item()
        total_samples += images.size(0)

        if batch_idx % 100 == 0:
            print(f"  [{batch_idx:4d}/{len(loader)}] "
                  f"loss={loss.item():.4f}", end='\r')

    avg_loss = total_loss / total_samples
    accuracy = 100.0 * total_correct / total_samples
    return avg_loss, accuracy


# ─────────────────────────────────────────────
# 검증
# ─────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    top5_correct = 0

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), \
                         labels.to(device, non_blocking=True)

        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total_correct += predicted.eq(labels).sum().item()

        # Top-5 accuracy
        _, top5_pred = outputs.topk(5, dim=1)
        top5_correct += top5_pred.eq(labels.view(-1, 1)).sum().item()

        total_samples += images.size(0)

    avg_loss = total_loss / total_samples
    top1_acc = 100.0 * total_correct / total_samples
    top5_acc = 100.0 * top5_correct / total_samples
    return avg_loss, top1_acc, top5_acc


# ─────────────────────────────────────────────
# Cosine Annealing with Warmup
# ─────────────────────────────────────────────
def get_scheduler(optimizer, config, steps_per_epoch):
    """Warmup + CosineAnnealingLR"""
    warmup_steps = config['warmup_epochs'] * steps_per_epoch
    total_steps  = config['num_epochs'] * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159)).item())

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────
# 메인 학습 함수
# ─────────────────────────────────────────────
def train(config=None):
    if config is None:
        config = DEFAULT_CONFIG

    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] Device: {device}")
    if torch.cuda.is_available():
        print(f"[Train] GPU: {torch.cuda.get_device_name(0)}")

    # 저장 디렉토리 생성
    save_dir = Path(config['save_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)

    # 데이터 로드
    print("[Train] Loading dataset...")
    train_loader, val_loader, class_names = get_dataloaders(
        config['data_dir'],
        batch_size=config['batch_size'],
        img_size=config['img_size'],
        num_workers=config['num_workers'],
    )

    # 모델 초기화
    model = get_model(
        num_classes=config['num_classes'],
        dropout_rate=config['dropout']
    ).to(device)

    # Multi-GPU 지원
    if torch.cuda.device_count() > 1:
        print(f"[Train] Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    # Loss: Label Smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=config['label_smoothing'])

    # Optimizer: SGD with Nesterov momentum
    optimizer = optim.SGD(
        model.parameters(),
        lr=config['lr'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay'],
        nesterov=True,
    )

    # Scheduler
    scheduler = get_scheduler(optimizer, config, len(train_loader))

    # Mixed precision scaler
    scaler = GradScaler()

    # 학습 기록
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_top1': [], 'val_top5': [],
        'lr': []
    }
    best_val_acc = 0.0
    patience_counter = 0

    print(f"\n[Train] Starting training for {config['num_epochs']} epochs...")
    print("=" * 60)

    for epoch in range(1, config['num_epochs'] + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        # 학습
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, scaler, device, config)

        # 검증
        val_loss, val_top1, val_top5 = validate(
            model, val_loader, criterion, device)

        # 스케줄러 스텝
        scheduler.step()

        # 기록
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_top1'].append(val_top1)
        history['val_top5'].append(val_top5)
        history['lr'].append(current_lr)

        epoch_time = time.time() - epoch_start

        print(f"[Epoch {epoch:3d}/{config['num_epochs']}] "
              f"Train: loss={train_loss:.4f} acc={train_acc:.1f}% | "
              f"Val: loss={val_loss:.4f} top1={val_top1:.1f}% top5={val_top5:.1f}% | "
              f"LR={current_lr:.5f} | {epoch_time:.0f}s")

        # 최고 모델 저장
        if val_top1 > best_val_acc:
            best_val_acc = val_top1
            patience_counter = 0

            # DataParallel 래퍼 제거 후 저장
            model_to_save = model.module if hasattr(model, 'module') else model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'config': config,
                'class_names': class_names,
            }, save_dir / 'best_model.pt')
            print(f"  ✓ Best model saved! val_top1={best_val_acc:.2f}%")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= config['patience']:
            print(f"\n[Train] Early stopping at epoch {epoch} "
                  f"(no improvement for {config['patience']} epochs)")
            break

        # 주기적 체크포인트 (매 10 에폭)
        if epoch % 10 == 0:
            model_to_save = model.module if hasattr(model, 'module') else model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'val_acc': val_top1,
                'config': config,
                'class_names': class_names,
            }, save_dir / f'checkpoint_epoch{epoch}.pt')

    # 학습 기록 저장
    with open(save_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 60)
    print(f"[Train] Training complete!")
    print(f"[Train] Best validation Top-1: {best_val_acc:.2f}%")
    print(f"[Train] Model saved to: {save_dir / 'best_model.pt'}")

    return history, best_val_acc


# ─────────────────────────────────────────────
# CLI 진입점
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Food-101 CNN Training')
    parser.add_argument('--data_dir',    default='./food-101')
    parser.add_argument('--save_dir',    default='./models')
    parser.add_argument('--batch_size',  type=int,   default=64)
    parser.add_argument('--num_epochs',  type=int,   default=50)
    parser.add_argument('--lr',          type=float, default=0.1)
    parser.add_argument('--img_size',    type=int,   default=224)
    parser.add_argument('--num_workers', type=int,   default=4)
    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()
    config.update(vars(args))

    train(config)
