"""
Custom CNN for Food-101 Classification
ResNet-inspired architecture, trained from scratch (no pretrained weights)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    Residual block with skip connection.
    두 개의 3x3 conv + BN + ReLU, stride 옵션으로 다운샘플링 가능.
    """
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Skip connection: 채널/해상도가 달라지면 1x1 conv로 맞춤
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

        self.dropout = nn.Dropout2d(p=0.05)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out, inplace=True)
        return out


class BottleneckBlock(nn.Module):
    """
    Bottleneck block: 1x1 → 3x3 → 1x1 conv (더 깊은 네트워크용)
    """
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1):
        super(BottleneckBlock, self).__init__()
        mid_channels = out_channels // self.expansion

        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)

        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)

        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out, inplace=True)
        return out


class FoodCNN(nn.Module):
    """
    Food-101 분류를 위한 커스텀 CNN
    
    구조 요약:
    - Stem: 64채널 7x7 conv (공격적인 초기 특징 추출)
    - Stage 1: 64채널 x 2 blocks
    - Stage 2: 128채널 x 2 blocks (stride=2 다운샘플)
    - Stage 3: 256채널 x 2 blocks (stride=2 다운샘플)
    - Stage 4: 512채널 x 2 blocks (stride=2 다운샘플)
    - Global Average Pooling
    - FC: 512 → 101
    
    파라미터 수: ~약 11M (ResNet-18과 유사)
    """

    def __init__(self, num_classes=101, dropout_rate=0.4):
        super(FoodCNN, self).__init__()

        # Stem: 초기 특징 추출
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Residual stages
        self.stage1 = self._make_stage(64,  64,  num_blocks=2, stride=1)
        self.stage2 = self._make_stage(64,  128, num_blocks=2, stride=2)
        self.stage3 = self._make_stage(128, 256, num_blocks=2, stride=2)
        self.stage4 = self._make_stage(256, 512, num_blocks=2, stride=2)

        # Classification head
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc = nn.Linear(512, num_classes)

        # 가중치 초기화 (He initialization)
        self._initialize_weights()

    def _make_stage(self, in_channels, out_channels, num_blocks, stride):
        layers = [ResidualBlock(in_channels, out_channels, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)        # [B, 64, 56, 56]
        x = self.stage1(x)      # [B, 64, 56, 56]
        x = self.stage2(x)      # [B, 128, 28, 28]
        x = self.stage3(x)      # [B, 256, 14, 14]
        x = self.stage4(x)      # [B, 512, 7, 7]
        x = self.global_avg_pool(x)  # [B, 512, 1, 1]
        x = x.view(x.size(0), -1)   # [B, 512]
        x = self.dropout(x)
        x = self.fc(x)          # [B, 101]
        return x

    def get_param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def get_model(num_classes=101, dropout_rate=0.4):
    """모델 인스턴스 반환"""
    model = FoodCNN(num_classes=num_classes, dropout_rate=dropout_rate)
    print(f"[Model] FoodCNN initialized")
    print(f"[Model] Total trainable parameters: {model.get_param_count():,}")
    return model


if __name__ == "__main__":
    # 모델 테스트
    model = get_model()
    dummy = torch.randn(4, 3, 224, 224)
    out = model(dummy)
    print(f"[Test] Input: {dummy.shape} → Output: {out.shape}")
