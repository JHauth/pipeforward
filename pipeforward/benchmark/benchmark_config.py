from dataclasses import dataclass
from typing import Callable, Optional
import torch
from torch.utils.data import DataLoader


def default_loss_parser(loss: torch.Tensor) -> float:
    return loss.item()


def default_correct_parser(res: torch.Tensor, target: torch.Tensor) -> int:
    return 0


@dataclass
class BenchmarkConfig:
    enabled: bool = False
    output_file_name: Optional[str] = "benchmark"
    test_per_epoch: bool = False
    test_dataloader: Optional[DataLoader] = None
    benchmark_mem: bool = False
    benchmark_details: bool = False
    # Optional callback hooks
    get_loss: Callable[[torch.Tensor], float] = default_loss_parser
    get_correct: Callable[[torch.Tensor, torch.Tensor], int] = default_correct_parser
