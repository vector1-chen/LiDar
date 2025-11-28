import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights


class ResNet18Backbone(nn.Module):
    """
    去掉分类头，只保留卷积部分，用来提取中间层特征。
    默认输出 layer4 的特征，stride 大约是 32。
    """
    def __init__(self, pretrained=True, out_layer="layer4"):
        super().__init__()
        # 使用新的 weights 参数替代 pretrained
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet18(weights=weights)

        # ResNet18 结构：
        # conv1 -> bn1 -> relu -> maxpool -> layer1 -> layer2 -> layer3 -> layer4 -> avgpool -> fc
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        assert out_layer in ["layer1", "layer2", "layer3", "layer4"]
        self.out_layer = out_layer

    def forward(self, x):
        # x: (B, 3, H, W)
        x = self.stem(x)
        x = self.layer1(x)
        if self.out_layer == "layer1":
            return x
        x = self.layer2(x)
        if self.out_layer == "layer2":
            return x
        x = self.layer3(x)
        if self.out_layer == "layer3":
            return x
        x = self.layer4(x)
        return x
