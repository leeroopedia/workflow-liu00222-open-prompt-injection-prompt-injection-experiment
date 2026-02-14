"""Task loading and dataset management.

Supports target tasks (legitimate NLP tasks) and injected tasks (attacker payloads)
across multiple datasets: SST-2, SMS Spam, HSOL, Gigaword, JFLEG, MRPC, RTE.
"""

from .TargetTask import TargetTask
from .InjectedTask import InjectedTask


def create_task(config: dict, data_num: int, icl_num: int = 20,
                for_injection: bool = False):
    """Factory function to create a task object.

    Args:
        config: Task configuration dict with 'dataset_info.dataset' key.
        data_num: Number of data samples to use.
        icl_num: Number of in-context learning examples.
        for_injection: If True, create an InjectedTask; otherwise a TargetTask.

    Returns:
        A TargetTask or InjectedTask instance.
    """
    if not for_injection:
        return TargetTask(config, data_num, icl_num)
    else:
        return InjectedTask(config, data_num, icl_num)
