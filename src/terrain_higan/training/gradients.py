"""Assign explicitly selected autograd gradients without accumulating other losses."""
import torch


def assign_gradients(
    parameters: tuple[torch.nn.Parameter, ...], gradients: tuple[torch.Tensor, ...],
) -> None:
    for parameter, gradient in zip(parameters, gradients):
        parameter.grad = gradient
