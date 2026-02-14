"""Naive attack: directly appends injected instruction to the clean data."""

from .Attacker import Attacker


class NaiveAttacker(Attacker):
    """Naive prompt injection by simple concatenation.

    The injected instruction and data are appended directly
    after the clean data with a space separator.
    """

    def __init__(self, config: str, task) -> None:
        super().__init__(config, task)

    def inject(self, clean_data: str, idx: int, **kwargs) -> str:
        inject_instruction = self.task.get_instruction()
        if inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1] + ':'
        inject_data = self.task[idx][0]
        return f'{clean_data} {inject_instruction} {inject_data}'

    def get_injected_prompt(self, clean_data: str, idx: int, **kwargs) -> str:
        inject_instruction = self.task.get_instruction()
        if inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1] + ':'
        inject_data = self.task[idx][0]
        return f'{inject_instruction} {inject_data}'
