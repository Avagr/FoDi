"""Class to build metrics for a model based on the loss"""
import logging
from typing import Dict, Union

import torch
import torchmetrics
import wandb
from torchmetrics import Metric, MeanMetric
from wandb.sdk.data_types.base_types.wb_value import WBValue

__all__ = ["LossMetrics"]

log = logging.getLogger(__name__)


def _is_hist(metric_name):
    return (metric_name in ["HighResSelection", "HighResVals"]) or metric_name.endswith("Hist")


class LossMetrics:
    """Aggregates loss metrics from a forward pass"""

    def __init__(self, device):
        self.device = device
        self.eval_metrics: Dict[str, MeanMetric] = dict(
            CrossEntropyLoss=MeanMetric("error").to(device),
            ZLoss=MeanMetric("error").to(device),
            Accuracy=MeanMetric("error").to(device),
        )

    def reset(self) -> None:
        if isinstance(self.eval_metrics, Metric):
            self.eval_metrics.reset()
        else:
            for metric in self.eval_metrics.values():
                metric.reset()

    def compute(self) -> Dict[str, Union[float, WBValue]]:
        metrics = {}
        for k, v in self.eval_metrics.items():
            if _is_hist(k):
                metrics[k] = wandb.Histogram(v.compute().detach().cpu().numpy(), num_bins=100)
            elif v.weight > 0:
                metrics[k] = v.compute().item()
        return metrics

    def update(
        self,
        batch: Dict[str, torch.Tensor],
        model_out,
        cross_entropy_loss: torch.Tensor,
        zloss: torch.Tensor
    ) -> None:
        labels = model_out.labels if model_out.labels is not None else batch["labels"]
        pred = torch.argmax(model_out.logits, dim=-1)
        loss_masks = model_out.loss_masks if model_out.loss_masks is not None else batch["loss_masks"]
        if len(pred.shape) == 2:
            loss_masks = loss_masks * (loss_masks > 0)
            total_weight = loss_masks.sum()
            accuracy = ((pred.flatten() == labels.flatten()).float() * loss_masks.flatten()).sum().item()
        else:
            loss_masks = loss_masks.view(-1)
            valid = loss_masks > 0
            loss_masks = loss_masks[valid]
            total_weight = loss_masks.sum()
            accuracy = ((pred == labels.flatten()[valid]).float() * loss_masks).sum().item()

        self.eval_metrics["CrossEntropyLoss"].update(cross_entropy_loss/total_weight if total_weight != 0.0 else 0.0, total_weight)
        if zloss is not None:
            self.eval_metrics["ZLoss"].update(zloss/total_weight if total_weight != 0.0 else 0.0, total_weight)
        self.eval_metrics["Accuracy"].update(accuracy/total_weight if total_weight != 0.0 else 0.0, total_weight)

        if model_out.metrics is not None:
            for name, val in model_out.metrics.items():
                if _is_hist(name):
                    if name not in self.eval_metrics:
                        self.eval_metrics[name] = torchmetrics.CatMetric("error")
                    self.eval_metrics[name].update(val)
                else:
                    if name not in self.eval_metrics:
                        self.eval_metrics[name] = MeanMetric("error").to(cross_entropy_loss.device)
                    try:
                        if isinstance(val, tuple):
                            self.eval_metrics[name].update(val[0]/val[1], val[1])
                        else:
                            self.eval_metrics[name].update(val, 1)
                    except Exception as e:
                        e.add_note(f"Error processing metric {name}")
                        raise e
