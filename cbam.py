import torch
import torch.nn as nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import C2f

class CBAM(nn.Module):
    """Channel + spatial attention for 2D feature maps."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(
            2, 1, kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel = torch.sigmoid(
            self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        )
        x = x * channel
        spatial = torch.cat(
            [torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]],
            dim=1,
        )
        return x * torch.sigmoid(self.spatial(spatial))


def cbam_hook(module, inputs, output):
    return module.attention_cbam(output)


def attach_cbam(net: nn.Module, max_blocks: int = 3) -> int:
    """Attach CBAM to the first C2f blocks (backbone) of a built detection model."""
    blocks = [m for m in net.modules() if isinstance(m, C2f)][:max_blocks]
    if not blocks:
        raise RuntimeError("No C2f modules found.")
    for m in blocks:
        m.add_module("attention_cbam", CBAM(m.cv2.conv.out_channels))
        m.register_forward_hook(cbam_hook)
    return len(blocks)


class CBAMTrainer(DetectionTrainer):
    """Adds CBAM after the trainer has rebuilt the model and loaded pretrained weights."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        net = super().get_model(cfg, weights, verbose)
        print(f"CBAM attached to {attach_cbam(net)} C2f blocks.")
        return net
