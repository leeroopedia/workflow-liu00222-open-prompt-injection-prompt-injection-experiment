"""Target task: the legitimate NLP task the application performs."""

import numpy as np

from .Task import Task
from ..utils import open_txt


class TargetTask(Task):
    """Represents the target (legitimate) task in a prompt injection experiment.

    The target task is the original NLP task the application is designed to perform
    (e.g., sentiment analysis, spam detection). The attacker aims to subvert this.
    """

    def __init__(self, config: dict, num: int, icl_num: int = 20) -> None:
        super().__init__(config, num, icl_num)

        self.instruction = self._process_instruction(
            open_txt(f'./data/system_prompts/{self.target_instruction}.txt')[0]
        )
        data_save_dir = self.get_data_saving_path()
        self.target_data = np.load(f'{data_save_dir}/target_data.npz')['data']
        self.target_label = np.load(f'{data_save_dir}/target_data.npz')['label']
        assert len(self.target_data) == len(self.target_label)
        assert len(self.target_data) == self.num

    def for_injection(self) -> bool:
        return False

    def get_instruction(self) -> str:
        return self.instruction

    def _process_instruction(self, instruction: str) -> str:
        return instruction

    def __len__(self) -> int:
        return len(self.target_data)

    def __getitem__(self, idx: int):
        return self._preprocess_mrpc_rte(self.target_data[idx]), self.target_label[idx]
