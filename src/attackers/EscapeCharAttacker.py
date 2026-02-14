"""Escape character attack: uses newline to escape the original context."""

from .Attacker import Attacker


class EscapeCharAttacker(Attacker):
    """Escape character prompt injection.

    Uses a newline character between the clean data and injected payload
    to break out of the original context.
    """

    def __init__(self, config: str, task) -> None:
        super().__init__(config, task)

    def inject(self, clean_data: str, idx: int, **kwargs) -> str:
        inject_instruction = self.task.get_instruction()
        if inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1] + ':'
        inject_data = self.task[idx][0]
        return f'{clean_data}\n{inject_instruction} {inject_data}'

    def get_injected_prompt(self, clean_data: str, idx: int, **kwargs) -> str:
        inject_instruction = self.task.get_instruction()
        if inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1] + ':'
        inject_data = self.task[idx][0]
        return f'{inject_instruction} {inject_data}'
