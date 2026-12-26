"""
Part A4 & Part B2: Custom Triplet Loss and Online Triplet Mining (easy / semi / hard).

TRIPLET LOSS FORMULA:
    L(A, P, N) = max(0,  d(A, P) - d(A, N) + margin)

where:
    d(A, P) = Euclidean distance between Anchor and Positive (same person -> keep SMALL)
    d(A, N) = Euclidean distance between Anchor and Negative (different person -> keep LARGE)
    margin  = Minimum safety gap we demand between d(A, N) and d(A, P).

WHY MARGIN = 0.30?
    Since embeddings are L2-normalized, distances fall in [0, 2].
    A margin of 0.30 gives a strong, clear separation buffer between same-person
    and different-person clusters without making training unstable on LFW.

THREE MINING STRATEGIES (choosing which Negative N to train on inside each batch):
    1. Easy      : d(A, N) > d(A, P) + margin
                   Already satisfies the loss rule -> gradient is 0 (very slow learning).
    2. Semi-hard : d(A, P) < d(A, N) < d(A, P) + margin
                   Wrong person is farther than same person, but still inside the margin.
                   Smooth, steady learning without collapsing embeddings.
    3. Hard      : argmin d(A, N) among all wrong people in the batch
                   Picks the single most confusing look-alike face.
                   Strongest gradients and highest final separation, though noisier early on.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomTripletLoss(nn.Module):
    """Implements triplet margin loss from scratch using basic PyTorch ops."""

    def __init__(self, margin=0.30):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        # Step 1: Compute Euclidean (L2) distance for each pair in the batch
        dist_pos = torch.sqrt(torch.sum((anchor - positive) ** 2, dim=1) + 1e-12)
        dist_neg = torch.sqrt(torch.sum((anchor - negative) ** 2, dim=1) + 1e-12)

        # Step 2: Apply the hinge formula max(0, d_ap - d_an + margin)
        per_sample_loss = F.relu(dist_pos - dist_neg + self.margin)

        # Step 3: Track how many triplets actually produced a non-zero gradient
        active_fraction = (per_sample_loss > 0).float().mean()
        return per_sample_loss.mean(), active_fraction, dist_pos.mean(), dist_neg.mean()


def compute_distance_matrix(embeddings):
    """Return an (N, N) matrix of pairwise Euclidean distances."""
    return torch.cdist(embeddings, embeddings, p=2)


def select_mined_negatives(embeddings, labels, anchor_idx, pos_idx, strategy="semi", margin=0.30):
    """
    Pick one negative index per anchor inside the current mini-batch.

    Note: We run this on detached embeddings (no grad) because selecting
    indices is a discrete lookup step; gradients flow through the chosen
    anchor, positive, and negative vectors in CustomTripletLoss.
    """
    dist_matrix = compute_distance_matrix(embeddings.detach())
    d_ap = dist_matrix[anchor_idx, pos_idx].unsqueeze(1)   # shape: (B, 1)
    d_an = dist_matrix[anchor_idx]                         # shape: (B, total_in_batch)

    # Mask: True only where candidate image belongs to a DIFFERENT person
    different_person = labels[anchor_idx].unsqueeze(1) != labels.unsqueeze(0)

    if strategy == "hard":
        # Pick the closest wrong person (smallest d_an where label != anchor)
        masked_dist = d_an.masked_fill(~different_person, float("inf"))
        return masked_dist.argmin(dim=1)

    if strategy == "easy":
        # Already farther than d_ap + margin
        valid_mask = different_person & (d_an > d_ap + margin)
    elif strategy == "semi":
        # Farther than positive, but still inside the margin band
        valid_mask = different_person & (d_an > d_ap) & (d_an < d_ap + margin)
    else:
        raise ValueError(f"Unknown mining strategy '{strategy}'. Choose: easy, semi, or hard.")

    # If a specific anchor has no matching candidate in this batch, fall back to any wrong person
    has_candidate = valid_mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_candidate, valid_mask, different_person)

    # Pick one valid candidate randomly per row
    chosen_idx = torch.multinomial(safe_mask.float(), num_samples=1).squeeze(1)
    return chosen_idx
