from __future__ import annotations

import torch
import torch.nn as nn

from .normalization import normalize_rss


class DistanceAwareConv(nn.Module):
    """Convolution layer with distance attenuation and spatial position bias."""

    def __init__(self, in_channels: int, out_channels: int, *, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.distance_weight = nn.Parameter(torch.tensor(2.0))
        self.spatial_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.position_bias = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        self.use_distance_aware = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if not self.use_distance_aware:
            return out + self.position_bias
        spatial_weight = torch.mean(x, dim=1, keepdim=True)
        spatial_features = self.spatial_conv(out)
        distance_decay = torch.sigmoid(spatial_features * spatial_weight.expand_as(spatial_features))
        return out * distance_decay + self.position_bias


class FrequencyAwarePropagation(nn.Module):
    """Independent adaptive propagation modeling for the four frequency channels."""

    def __init__(self, num_frequencies: int = 4) -> None:
        super().__init__()
        self.num_frequencies = num_frequencies
        self.freq_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(1, 16, kernel_size=3, padding=1),
                    nn.BatchNorm2d(16),
                    nn.ReLU(),
                    nn.Conv2d(16, 1, kernel_size=1),
                    nn.Sigmoid(),
                )
                for _ in range(num_frequencies)
            ]
        )
        self.freq_interaction = nn.Conv2d(num_frequencies, num_frequencies, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        freq_channels = x[:, : self.num_frequencies]
        other_channels = x[:, self.num_frequencies :]

        enhanced = []
        for idx in range(freq_channels.size(1)):
            freq_input = freq_channels[:, idx : idx + 1]
            enhanced.append(freq_input * self.freq_convs[idx](freq_input))

        if enhanced:
            freq_output = torch.cat(enhanced, dim=1)
            freq_output = self.freq_interaction(freq_output)
            if other_channels.numel():
                return torch.cat([freq_output, other_channels], dim=1)
            return freq_output
        return x


class PhysicsConstrainedActivation(nn.Module):
    """Clamp the output to a physically plausible RSS range."""

    def __init__(self, rss_min: float = -95.0, rss_max: float = -10.0) -> None:
        super().__init__()
        rss_min_norm = normalize_rss(torch.tensor(rss_min))
        rss_max_norm = normalize_rss(torch.tensor(rss_max))
        self.register_buffer("rss_min_norm", rss_min_norm)
        self.register_buffer("rss_max_norm", rss_max_norm)
        self.adaptive_min = nn.Parameter(torch.tensor(0.1))
        self.adaptive_max = nn.Parameter(torch.tensor(0.9))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dynamic_min = self.rss_min_norm + self.adaptive_min * (self.rss_max_norm - self.rss_min_norm)
        dynamic_max = self.rss_max_norm - (1 - self.adaptive_max) * (self.rss_max_norm - self.rss_min_norm)

        input_mean = torch.mean(x, dim=(2, 3), keepdim=True)
        input_std = torch.std(x, dim=(2, 3), keepdim=True)

        adaptive_min_val = torch.clamp(input_mean - 2 * input_std, min=dynamic_min)
        adaptive_max_val = torch.clamp(input_mean + 2 * input_std, max=dynamic_max)
        return torch.clamp(x, min=adaptive_min_val, max=adaptive_max_val)


class PhysicsConsistencyLayer(nn.Module):
    """Keep local and global propagation consistency in the decoder."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        reduced = max(channels // 2, 1)
        self.consistency_conv = nn.Sequential(
            nn.Conv2d(channels, reduced, kernel_size=3, padding=1),
            nn.BatchNorm2d(reduced),
            nn.ReLU(),
            nn.Conv2d(reduced, channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.global_consistency = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // 4, 1), kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(max(channels // 4, 1), channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.attenuation_factor = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_weights = self.consistency_conv(x)
        global_weights = self.global_consistency(x)
        weights = local_weights * global_weights

        grad_x = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        grad_y = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        avg_grad = (grad_x.mean(dim=(2, 3), keepdim=True) + grad_y.mean(dim=(2, 3), keepdim=True))
        smoothness = torch.exp(-avg_grad * self.attenuation_factor)
        return x * weights * smoothness


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PyramidPooling(nn.Module):
    def __init__(self, in_channels: int, pool_sizes: list[int] | tuple[int, ...] = (1, 2, 3, 6)) -> None:
        super().__init__()
        self.pool_sizes = pool_sizes
        branch_channels = max(in_channels // 4, 1)
        self.avgpools = nn.ModuleList([nn.AdaptiveAvgPool2d(ps) for ps in pool_sizes])
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(branch_channels),
                    nn.ReLU(),
                )
                for _ in pool_sizes
            ]
        )
        fusion_in = in_channels + branch_channels * len(pool_sizes)
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        feats = [x]
        for pool, conv in zip(self.avgpools, self.convs):
            pooled = pool(x)
            projected = conv(pooled)
            upsampled = nn.functional.interpolate(projected, size=(h, w), mode="bilinear", align_corners=True)
            feats.append(upsampled)
        fused = torch.cat(feats, dim=1)
        return self.fusion(fused)


class EnhancedPhysicsRSSNet(nn.Module):
    """Cognition network with a ten-channel input by default."""

    def __init__(self, in_channels: int = 10, out_channels: int = 4, features: tuple[int, ...] = (64, 128, 256, 512)) -> None:
        super().__init__()
        self.freq_preprocess = FrequencyAwarePropagation(num_frequencies=4)

        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        prev_channels = in_channels
        for idx, feat in enumerate(features):
            if idx == 0:
                self.encoder.append(DistanceAwareConv(prev_channels, feat))
            else:
                self.encoder.append(DoubleConv(prev_channels, feat))
            prev_channels = feat

        bottleneck_channels = features[-1] * 2
        self.bottleneck = DoubleConv(features[-1], bottleneck_channels)
        self.pyramid_pool = PyramidPooling(bottleneck_channels)

        self.ups = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.physics_layers = nn.ModuleList()
        for feat in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2))
            self.decoder.append(DoubleConv(feat * 2, feat))
            self.physics_layers.append(PhysicsConsistencyLayer(feat))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        self.attention = nn.Sequential(
            nn.Conv2d(features[0], max(features[0] // 4, 1), kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(max(features[0] // 4, 1), out_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.physics_activation = PhysicsConstrainedActivation()

    def forward(self, x: torch.Tensor, *, return_embedding: bool = False):
        _, _, h, w = x.shape
        x = self.freq_preprocess(x)

        skips = []
        current = x
        for idx, stage in enumerate(self.encoder):
            current = stage(current)
            skips.append(current)
            if idx < len(self.encoder) - 1:
                current = self.pool(current)

        current = self.bottleneck(current)
        current = self.pyramid_pool(current)
        embedding = nn.functional.adaptive_avg_pool2d(current, 1).flatten(1) if return_embedding else None

        skips = skips[::-1]
        for idx, (upsample, decoder, physics) in enumerate(zip(self.ups, self.decoder, self.physics_layers)):
            current = upsample(current)
            skip = skips[idx]
            if current.shape[2:] != skip.shape[2:]:
                current = nn.functional.interpolate(current, size=skip.shape[2:], mode="bilinear", align_corners=False)
            current = torch.cat([skip, current], dim=1)
            current = decoder(current)
            current = physics(current)

        output = self.final_conv(current)
        attention = self.attention(current)
        output = output * attention

        if output.shape[2:] != (h, w):
            output = nn.functional.interpolate(output, size=(h, w), mode="bilinear", align_corners=False)

        prediction = self.physics_activation(output)
        return (prediction, embedding) if return_embedding else prediction


__all__ = [
    "EnhancedPhysicsRSSNet",
]
