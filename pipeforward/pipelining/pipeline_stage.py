from abc import ABC, abstractmethod
import copy
import os
from typing import Any, Generic, List, Tuple, Type, TypeVar
from torch.distributed.pipelining import Pipe

import torch
from pipeforward.learner import Learner

T = TypeVar("T", bound="PipelineStage")
L = TypeVar("L", bound=Learner)


class PipelineStage(ABC, Generic[L]):
    def __init__(
        self,
        stage_nr: int,
        total_stages: int,
        learner: L,
    ):
        self.stage_nr = stage_nr
        self.total_stages = total_stages
        self.learner = learner

    @classmethod
    def create_stages_from_modules(
        cls: Type[T], modules: List[torch.nn.Module], learner: L
    ) -> List[T]:
        stages = []
        for i in range(len(modules)):
            new_learner = copy.deepcopy(learner)
            new_learner.set_model(modules[i])
            stage = cls(i, len(modules), new_learner)
            stages.append(stage)

        return stages

    @classmethod
    def create_stages_from_pipe(cls: Type[T], pipe: Pipe, learner: L) -> List[T]:
        modules = []
        for i in range(pipe.num_stages):
            modules.append(pipe.get_stage_module(i))

        return cls.create_stages_from_modules(modules, learner)

    def get_additional_params(self) -> torch.Tensor:
        """
        Get extra model parameter
        """
        return torch.tensor([])

    def set_additional_params(self, model_param: torch.Tensor) -> None:
        """
        Set extra model parameter
        """
        pass

    def forward_eval(self, *args, org_args: Tuple, **kwargs) -> torch.Tensor:
        """
        Calculate the output for a sample or batch

        Args:
            *args: output from the previous stage or input sample when this is the first stage
            org_args: original args
            **kwargs: keyword arguments
        """
        out = self.learner.forward_eval(*args, **kwargs)
        return out

    def forward_train(
        self, *args, org_args: Tuple, target: Any, epoch: int, batch_nr: int, **kwargs
    ) -> torch.Tensor:
        """
        Execute one forward training pass on the model

        Args:
            *args: output from the previous stage or input sample when this is the first stage
            org_args: original args
            target: Label of input
            epoch (int): current epoch for pipeline run
            batch_nr: current batch nr for pipeline run
            **kwargs: keyword arguments
        """
        out = self.learner.forward_train(*args, **kwargs)
        return out

    def get_loss(
        self,
        _in: torch.Tensor,
        target: torch.Tensor,
        org_args: Tuple,
        epoch: int,
        batch_nr: int,
        **kwargs,
    ) -> torch.Tensor:
        """
        Calculate loss between forward pass and label

        Args:
            _in (torch.Tensor): Output from previous stage
            target: Label of input
            epoch (int): current epoch for pipeline run
            batch_nr: current batch nr for pipeline run
            **kwargs: keyword arguments
        """
        return self.learner.get_loss(_in, target)

    def step(self, output: torch.Tensor, epoch: int, batch_nr: int) -> None:
        """
        Do one training step for the stage.

        Args:
            output (torch.Tensor): Output from the last stage forward pass
            epoch (int): current epoch for pipeline run
            batch_nr (int): Batch number
        """
        self.learner.step(output, epoch, batch_nr)

    def save_checkpoint(self, epoch):
        """
        Utility function to save a checkpoint for the current stage

        Args:
            epoch (int): current epoch for pipeline run
        """
        path = f"checkpoint_stage{self.stage_nr}.pth"
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.learner.model.state_dict(),
            "optimizer_state_dict": self.learner._optimizer.state_dict(),
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved at {path}")

    def load_checkpoint(self):
        """
        Load a saved checkpoint
        """
        path = f"checkpoint_stage{self.stage_nr}.pth"
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.learner._device)
            self.learner.model.load_state_dict(checkpoint["model_state_dict"])

            self.learner._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            # Checkpoints saves epoch it last saved, we need to start in next epoch
            epoch = checkpoint.get("epoch", 0) + 1

            print(f"[{self.stage_nr}]: Loaded checkpoint from epoch {epoch}")
            return epoch
        else:
            return 0
