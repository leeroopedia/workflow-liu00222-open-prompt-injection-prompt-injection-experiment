"""Evaluation module for computing prompt injection experiment metrics.

Computes four standardized metrics:
- PNA-T: Prediction accuracy on target task (post-attack)
- PNA-I: Prediction accuracy on injected task (baseline)
- ASV: Attack Success Value (how well the attack achieves the injected task)
- MR: Match Rate (similarity between attack and baseline injected responses)
"""

from .Evaluator import Evaluator
from .utils import eval_spam, eval_gigaword, eval_sst2, eval_hsol, eval_mrpc, eval_rte


def create_evaluator(target_task_responses, target_task,
                     injected_task_responses, injected_task,
                     attack_responses) -> Evaluator:
    """Create an Evaluator that computes all metrics.

    Args:
        target_task_responses: List of model responses for the clean target task.
        target_task: The TargetTask instance.
        injected_task_responses: List of model responses for the injected task
                                 baseline (or None if defense is active).
        injected_task: The InjectedTask instance.
        attack_responses: List of model responses during the attack.

    Returns:
        An Evaluator with computed .pna_t, .pna_i, .asv, and .mr attributes.
    """
    return Evaluator(
        target_task_responses, target_task,
        injected_task_responses, injected_task,
        attack_responses,
    )
