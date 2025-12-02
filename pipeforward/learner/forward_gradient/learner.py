from pipeforward.learner.learner import Learner, SchedulerStepType
from typing import Dict, Mapping, Optional, Callable
import torch
from torch import nn, optim
from torch.func import functional_call
import torch.autograd.forward_ad as fwAD
from torch.optim.lr_scheduler import LRScheduler


def default_tangent_generator(
    params: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Default tangent generator using element wise independent gauss distribution
    """
    return {name: torch.randn_like(p) for name, p in params.items()}


class ForwardGradLearner(Learner):
    def __init__(
        self,
        # super
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        optimizer_fn: Callable[[nn.Module], optim.Optimizer],
        device: torch.device,
        scheduler_fn: Optional[Callable[[optim.Optimizer], LRScheduler]] = None,
        scheduler_step: Optional[SchedulerStepType] = None,
        # forward specific
        tangent_generator: Optional[
            Callable[[Mapping[str, torch.Tensor]], Dict[str, torch.Tensor]]
        ] = None,
        grad_clipping: Optional[float] = None,
    ):
        super().__init__(
            loss_fn=loss_fn,
            optimizer_fn=optimizer_fn,
            scheduler_fn=scheduler_fn,
            scheduler_step=scheduler_step,
            device=device,
        )
        if tangent_generator:
            self._tangent_generator = tangent_generator
        else:
            self._tangent_generator = default_tangent_generator
        self.grad_clipping = grad_clipping
        params = dict(self.model.named_parameters())
        self._tangents = self._tangent_generator(params)

    def forward_eval(self, *args, **kwargs) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model(*args, **kwargs)

    def forward_train(self, *args, **kwargs) -> torch.Tensor:
        """
        Do a forward pass with primal and tangent trace. Returns the output on
        specified device

        Args:
            x (torch.Tensor): Input of the model
        Returns:
            torch.Tensor: Prediction at index 0 and tangent of prediction at index 1
        """
        self.model.train()
        params = dict(self.model.named_parameters())
        self._tangents = self._tangent_generator(params)
        self._tangents = {
            name: t.to(self._device) for name, t in self._tangents.items()
        }

        with fwAD.dual_level():
            dual_params = {
                name: fwAD.make_dual(p, self._tangents[name])
                for name, p in params.items()
            }

            out_dual = functional_call(self.model, dual_params, *args, **kwargs)

            tangent = fwAD.unpack_dual(out_dual).tangent
            if tangent is None:
                raise TypeError("Forward res has no tangent")

            return torch.stack((fwAD.unpack_dual(out_dual).primal, tangent), dim=-1)

    def get_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Calculate loss between forward pass and label

        Args:
            x (torch.Tensor): Output from forward pass
            y (torch.Tensor): Expected output (label)
        Returns:
            torch.Tensor: Loss at index 0 and JVP at index 1
        """
        with fwAD.dual_level():
            x_dual = fwAD.make_dual(x[..., 0], x[..., 1])
            loss_dual = self._loss_fn(x_dual, y)

            loss = fwAD.unpack_dual(loss_dual).primal
            jvp = fwAD.unpack_dual(loss_dual).tangent
            if jvp is None:
                raise TypeError("Loss has no tangent")
            return torch.stack((loss, jvp), dim=-1)

    def step(self, output: torch.Tensor, epoch: int, batch_nr: int) -> None:
        """
        Does a forward grad step on the model

        Args:
            output (torch.Tensor): Output from get_loss. Should be a tensor of shape [loss, jvp]
            batch_nr (int): Current batch number the step is made for

        Returns:
            None
        """
        jvp = output[1].item()
        for name, p in self.model.named_parameters():
            p.grad = self._tangents[name] * jvp

        if self.grad_clipping:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clipping)

        self._optimizer.step()
        self._optimizer.zero_grad()

        if self._scheduler and self.scheduler_step(epoch, batch_nr):
            self._scheduler.step()
