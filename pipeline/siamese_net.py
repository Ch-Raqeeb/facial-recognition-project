"""
Part B1: Siamese Neural Network with shared weights and L2-normalized embeddings.

Architecture overview (designed and trained from scratch in PyTorch):
  Input image: (Batch, 3, 96, 96)
    -> Stage 1: ResidualConvBlock(3   -> 32)  + MaxPool (48x48)
    -> Stage 2: ResidualConvBlock(32  -> 64)  + MaxPool (24x24)
    -> Stage 3: ResidualConvBlock(64  -> 128) + MaxPool (12x12)
    -> Stage 4: ResidualConvBlock(128 -> 256) + MaxPool (6x6)
    -> Global Average Pooling (256)
    -> Dropout(0.20)
    -> Linear(256 -> embedding_size)   [default: 64]
    -> L2 Normalization (vector length = 1.0)

Why L2 normalization?
  Every face vector sits on a unit sphere (length 1).
  So Euclidean distance between any two faces is always between 0 and 2,
  which makes picking a distance threshold simple and reliable.

Why 64-dimensional embeddings?
  - Compact enough to avoid overfitting on LFW's limited photos per person.
  - Fast Euclidean distance calculation during live webcam streaming on CPU.
  - Still expressive enough to separate thousands of identities.
"""

import torch.nn as nn
import torch.nn.functional as F


class ResidualConvBlock(nn.Module):
    """
    A simple two-convolution block with a skip (residual) connection.

    If input and output channels differ, a 1x1 convolution adjusts the shortcut
    so we can add input + output element-wise.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        # Shortcut connection matches shape when channel count changes
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.activation = nn.LeakyReLU(0.1, inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv_path(x) + self.shortcut(x)
        out = self.activation(out)
        out = self.pool(out)
        return out


class FaceEmbedder(nn.Module):
    """Maps a cropped RGB face image to a fixed-size L2-normalized embedding vector."""

    def __init__(self, embedding_size=64, dropout=0.20):
        super().__init__()
        self.embedding_size = embedding_size

        self.backbone = nn.Sequential(
            ResidualConvBlock(3, 32),
            ResidualConvBlock(32, 64),
            ResidualConvBlock(64, 128),
            ResidualConvBlock(128, 256),
        )

        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, embedding_size),
        )

    def forward(self, x):
        features = self.backbone(x)
        raw_vector = self.projection(features)
        # Scale every vector so its Euclidean norm equals 1.0
        unit_vector = F.normalize(raw_vector, p=2, dim=1)
        return unit_vector


class SiameseTripletNet(nn.Module):
    """
    Siamese wrapper that explicitly passes Anchor, Positive, and Negative
    through the EXACT SAME shared-weight FaceEmbedder network.
    """

    def __init__(self, embedding_size=64, dropout=0.20):
        super().__init__()
        self.embedder = FaceEmbedder(embedding_size=embedding_size, dropout=dropout)

    def encode_one(self, images):
        """Encode a single batch of face images (used at test time & web server)."""
        return self.embedder(images)

    def forward(self, anchor, positive, negative):
        """Encode a triplet using shared weights."""
        emb_a = self.embedder(anchor)
        emb_p = self.embedder(positive)
        emb_n = self.embedder(negative)
        return emb_a, emb_p, emb_n


def count_parameters(model):
    """Return total number of trainable weights (useful for viva!)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import torch
    net = SiameseTripletNet(embedding_size=64)
    dummy = torch.randn(4, 3, 96, 96)
    out = net.encode_one(dummy)
    print(f"Trainable parameters: {count_parameters(net):,}")
    print(f"Output shape: {tuple(out.shape)} | Norms: {out.norm(dim=1).tolist()}")
