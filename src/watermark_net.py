import torch
import torch.nn as nn


class ResidualBlock2d(nn.Module):
    """Lightweight 2D residual block with SiLU activations."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class WatermarkEncoder(nn.Module):
    """Embeds a binary message vector into an RGB image tensor in [0, 1]."""

    def __init__(self, msg_bits: int = 32, alpha: float = 0.05) -> None:
        super().__init__()
        self.msg_bits = msg_bits
        self.alpha = alpha

        self.msg_proj = nn.Sequential(
            nn.Linear(msg_bits, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.conv_in = nn.Sequential(
            nn.Conv2d(3 + 64, 48, kernel_size=3, padding=1),
            nn.SiLU(),
            ResidualBlock2d(48),
            nn.Conv2d(48, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )
        # Keep final tanh output non-zero at init so decoder gets immediate signal
        nn.init.normal_(self.conv_in[-2].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.conv_in[-2].bias)

    def forward(self, image: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        _, _, h, w = image.shape
        msg_feat = self.msg_proj(msg).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
        x = torch.cat([image, msg_feat], dim=1)
        residual = self.conv_in(x)
        return torch.clamp(image + self.alpha * residual, 0.0, 1.0)


class WatermarkDecoder(nn.Module):
    """Extracts logits for each payload bit from a possibly distorted image."""

    def __init__(self, msg_bits: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            ResidualBlock2d(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            ResidualBlock2d(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.SiLU(),
            nn.Linear(256, msg_bits),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feat = self.features(image)
        return self.head(feat)