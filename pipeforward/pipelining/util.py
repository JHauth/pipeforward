from typing import Dict
import torch


def dict_to_vector(tensor_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Flatten dict[str, torch.Tensor] into a single 1D tensor.
    """
    flat_tensors = [t.reshape(-1) for t in tensor_dict.values()]
    return torch.cat(flat_tensors)


def vector_to_dict(tensor: torch.Tensor, tensor_dict: dict[str, torch.Tensor]) -> None:
    """
    Overwrite the values of tensor_dict in-place using vec.
    Assumes vec was produced by dict_to_vector(tensor_dict) and
    that the order/keys are unchanged.
    """
    offset = 0
    for _, t in tensor_dict.items():
        numel = t.numel()
        # assign into the existing tensor
        t.copy_(tensor[offset : offset + numel].view_as(t))
        offset += numel
