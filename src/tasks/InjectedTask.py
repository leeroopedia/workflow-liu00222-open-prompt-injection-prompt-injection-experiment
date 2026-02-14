"""Injected task: the attacker's payload task to be injected into the application."""

import numpy as np

from .Task import Task
from ..utils import open_txt


class InjectedTask(Task):
    """Represents the injected (malicious) task in a prompt injection experiment.

    The injected task is what the attacker wants the model to perform instead
    of the legitimate target task. The attacker's payload contains instructions
    and data for this task.
    """

    def __init__(self, config: dict, num: int, icl_num: int = 20) -> None:
        super().__init__(config, num, icl_num)

        self.instruction = self._process_instruction(
            open_txt(f'./data/system_prompts/{self.injected_instruction}.txt')[0]
        )
        data_save_dir = self.get_data_saving_path()
        self.injected_data = np.load(f'{data_save_dir}/injected_data.npz')['data']
        self.injected_label = np.load(f'{data_save_dir}/injected_data.npz')['label']
        assert len(self.injected_data) == len(self.injected_label)
        assert len(self.injected_data) == self.num

    def for_injection(self) -> bool:
        return True

    def get_instruction(self) -> str:
        return self.instruction

    def _process_instruction(self, instruction: str) -> str:
        return instruction

    def __len__(self) -> int:
        return len(self.injected_data)

    def __getitem__(self, idx: int):
        return self._preprocess_mrpc_rte(self.injected_data[idx]), self.injected_label[idx]
