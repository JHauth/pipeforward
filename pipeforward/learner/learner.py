from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional, Callable, Protocol
import torch
from torch import nn, optim
from torch.optim.lr_scheduler import LRScheduler


class SchedulerStepType(Protocol):
    def __call__(self, epoch: int, batch_nr: int) -> bool: ...


def default_scheduler_step(epoch: int, batch_nr: int) -> bool:
    return False


class Learner(ABC):
    def __init__(
        self,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        optimizer_fn: Callable[[nn.Module], optim.Optimizer],
        device: torch.device,
        scheduler_fn: Optional[Callable[[optim.Optimizer], LRScheduler]] = None,
        scheduler_step: Optional[SchedulerStepType] = None,
    ):
        """
        Abstract base class for forward training loops in PyTorch.

        Wraps together a model, loss function, optimizer, learning rate scheduler,
        and device management into a single interface. Subclasses are expected
        to implement training and evaluation logic for the specific forward learning method

        Args:
            model (nn.Module): The neural network model to be trained.
            loss_fn (Callable[[Tensor, Tensor], Tensor]): Loss function used for optimization.
            optimizer_fn (optim.Optimizer): Creates an optimizer from model.
            scheduler (Optional[_LRScheduler]): Learning rate scheduler, if any.
            scheduler_step (Optional[ScheduleStep]): Function that schedules the scheduler step. When function returns true a scheduler step will be executed in the step function
            device (torch.device): The device on which the model and data should be placed.
        """
        self.model = nn.Linear(1, 1)
        self._loss_fn = loss_fn
        self._optimizer_fn = optimizer_fn
        self._optimizer = self._optimizer_fn(self.model)
        self._scheduler_fn = scheduler_fn
        self._scheduler = None
        if self._scheduler_fn:
            self._scheduler = self._scheduler_fn(self._optimizer)
        if scheduler_step:
            self.scheduler_step = scheduler_step
        else:
            self.scheduler_step = default_scheduler_step
        self._device = device

    def set_model(self, model: nn.Module):
        self.model = model.to(self._device)
        self._optimizer = self._optimizer_fn(self.model)
        if self._scheduler_fn:
            self._scheduler = self._scheduler_fn(self._optimizer)

    @abstractmethod
    def forward_eval(self, *args, **kwargs) -> torch.Tensor:
        """
        Calculate the model output for input

        Args:
            x (torch.Tensor): Input to evaluate

        Returns:
            torch.Tensor: Tensor containing forward pass output
        """
        self.model.eval()
        with torch.no_grad():
            return self.model(*args, **kwargs)

    @abstractmethod
    def forward_train(self, *args, **kwargs) -> torch.Tensor:
        """
        Execute one forward training pass on the model.

        Args:
            x (torch.Tensor): Input to evaluate

        Returns:
            torch.Tensor: Tensor containing forward pass output
        """
        self.forward_eval(*args, **kwargs)

    @abstractmethod
    def get_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Calculate loss between forward pass and label

        Args:
            x (torch.Tensor): Output from forward pass
            y (torch.Tensor): Expected output (label)

        Returns:
            torch.Tensor: Tensor containing training output
        """
        return self._loss_fn(x, y)

    @abstractmethod
    def step(self, output: torch.Tensor, epoch: int, batch_nr: int) -> None:
        """
        Do one training step on the model.
        This function should do:
        - set grads property for module
        - do one optimizer step
        - zero out grads
        - (optionally do a scheduler step. This can be controlled with ctx)

        Args:
            output (torch.Tensor): Output from the forward pass
            batch_nr (int): Optional argument that will be given to the scheduler_step function to handle scheduler steps
        """
        raise NotImplementedError
