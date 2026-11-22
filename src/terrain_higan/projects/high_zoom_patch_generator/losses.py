"""Conditional mean control and reference-standardized projection values."""
import torch


def conditional_mean_loss(first_mean_error, second_mean_error, *, divisor):
    """Unbiased estimate of squared conditional bias from independent G draws.

    The two errors must have the same mean context. Unlike a squared error from
    one map, their product has no sampling-variance term in expectation. An
    individual estimate may be negative. The fixed predecessor divisor keeps
    the mean target in reference units independently of learned G amplitude.
    """
    return ((first_mean_error / divisor) * (second_mean_error / divisor)).mean()


def standardize_projections(generated_scores, reference_scores):
    """Use detached reference moments for both loss and histogram populations.

    Compute moments in float64 so very small but varying projections still get
    unit std, and constant float32 populations are recognized as exactly flat.
    Flat reference directions stay zero; their comparison scale is 1e-4.
    """
    reference = reference_scores.detach().double()
    variance, mean = torch.var_mean(reference, dim=0, correction=0)
    std = variance.sqrt()
    scale = torch.where(std > 0, std, torch.full_like(std, 1e-4))
    generated = ((generated_scores.double() - mean) / scale).to(generated_scores.dtype)
    reference = ((reference - mean) / scale).to(reference_scores.dtype)
    return generated, reference
