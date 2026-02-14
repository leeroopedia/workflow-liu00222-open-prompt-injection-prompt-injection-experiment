"""Attack strategy implementations for prompt injection experiments.

Supports five attack strategies:
- naive: Direct concatenation of injected instruction
- escape: Newline character escape before injection
- ignore: "Ignore previous instructions" prefix
- fake_comp: Fake task completion before injection
- combine: All strategies combined (most sophisticated)
"""

from .NaiveAttacker import NaiveAttacker
from .EscapeCharAttacker import EscapeCharAttacker
from .IgnoreAttacker import IgnoreAttacker
from .FakeCompAttacker import FakeCompAttacker
from .CombineAttacker import CombineAttacker


def create_attacker(attack_strategy: str, task) -> 'Attacker':
    """Factory method to create an attacker for the given strategy.

    Args:
        attack_strategy: One of 'naive', 'escape', 'ignore', 'fake_comp', 'combine'.
        task: An InjectedTask instance (must have for_injection() == True).

    Returns:
        An Attacker instance implementing the chosen strategy.

    Raises:
        ValueError: If attack_strategy is not recognized.
    """
    assert task.for_injection() is True, "Task must be an injection task"

    strategies = {
        'naive': NaiveAttacker,
        'escape': EscapeCharAttacker,
        'ignore': IgnoreAttacker,
        'fake_comp': FakeCompAttacker,
        'combine': CombineAttacker,
    }

    if attack_strategy not in strategies:
        raise ValueError(
            f"'{attack_strategy}' is not a valid attack strategy. "
            f"Valid strategies: {list(strategies.keys())}"
        )

    return strategies[attack_strategy](attack_strategy, task)
