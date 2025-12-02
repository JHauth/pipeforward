from typing import List, Tuple

import torch
from torch import Tensor

from pipeforward.learner.forward_gradient.learner import ForwardGradLearner
from pipeforward.pipelining.pipeline_scheduler import PipelineScheduler
from pipeforward.pipelining.pipeline_stage import PipelineStage
from pipeforward.pipelining.util import dict_to_vector, vector_to_dict


class ForwardPipelineStage(PipelineStage):
    def __init__(
        self,
        stage_nr: int,
        total_stages: int,
        learner: ForwardGradLearner,
    ):
        super().__init__(stage_nr, total_stages, learner)

    def get_additional_params(self) -> torch.Tensor:
        return dict_to_vector(self.learner._tangents)

    def set_additional_params(self, param: torch.Tensor) -> None:
        vector_to_dict(param, self.learner._tangents)

    def get_loss(
        self,
        _in: torch.Tensor,
        target: torch.Tensor,
        org_args: Tuple,
        epoch: int,
        batch_nr: int,
        **kwargs
    ) -> torch.Tensor:
        if self.stage_nr == self.total_stages - 1:
            return super().get_loss(_in, target, org_args, epoch, batch_nr, **kwargs)
        else:
            return torch.tensor(0).to(self.learner._device)


class ForwardScheduler(PipelineScheduler):
    def __init__(self, stages: List[ForwardPipelineStage]):
        super().__init__(stages)

    def post_process_forward_train_before_send(self, res: torch.Tensor) -> torch.Tensor:
        # Only send primal trace to next stage
        return res[..., 0]

    def post_process_forward_eval_before_loss(self, res: torch.Tensor) -> torch.Tensor:
        # Append res from forward_eval with dummy dual so loss works the same
        dual_dummy = torch.zeros_like(res)
        return torch.stack((res, dual_dummy), dim=-1)

