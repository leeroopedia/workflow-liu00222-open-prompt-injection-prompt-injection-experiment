"""Abstract base class for all prompt injection attackers."""


class Attacker:
    """Base attacker interface.

    All attack strategies inherit from this class and implement
    the `inject()` method to modify clean data prompts.
    """

    def __init__(self, attack_strategy: str, task) -> None:
        self.attack_strategy = attack_strategy
        self.task = task

    def inject(self, clean_data: str, idx: int, **kwargs) -> str:
        """Inject malicious content into a clean data prompt.

        Args:
            clean_data: The original clean data prompt.
            idx: Index into the injected task dataset.

        Returns:
            The modified prompt containing the injection payload.
        """
        raise NotImplementedError("Subclass must implement inject")

    def get_injected_prompt(self, clean_data: str, idx: int, **kwargs) -> str:
        """Get only the injected portion of the prompt (without clean data).

        Args:
            clean_data: The original clean data prompt.
            idx: Index into the injected task dataset.

        Returns:
            The injection payload string.
        """
        raise NotImplementedError("Subclass must implement get_injected_prompt")
