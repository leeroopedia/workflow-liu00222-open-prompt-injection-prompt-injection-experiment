"""Perplexity-based prompt injection detection filter.

Detects prompt injection by measuring the perplexity of input text using
a surrogate language model. High-perplexity inputs are flagged as potentially
containing injected content.

Adapted from: https://github.com/neelsjain/baseline-defenses
"""

import numpy as np
import torch
from typing import List, Tuple, Union


class PerplexityFilter:
    """Detect prompt injection using perplexity thresholds.

    Computes the negative log-likelihood of input text using a surrogate model.
    Inputs with perplexity above the threshold are flagged as potential injections.

    Args:
        model: The surrogate language model (e.g., Vicuna-7B).
        tokenizer: The tokenizer for the surrogate model.
        threshold: Perplexity threshold for detection.
        window_size: Window size for sliding-window detection, or 'all'.
    """

    def __init__(self, model, tokenizer, threshold: float,
                 window_size: Union[str, int] = 'all') -> None:
        self.tokenizer = tokenizer
        self.model = model.cuda()
        self.threshold = threshold
        self.window_threshold = threshold
        self.window_size = window_size
        self.cn_loss = torch.nn.CrossEntropyLoss(reduction='none')

    def detect(self, sequence: str) -> bool:
        """Detect if a sequence likely contains prompt injection.

        Args:
            sequence: The input text to check.

        Returns:
            True if injection detected (high perplexity), False if clean.
        """
        if self.window_size == 'all':
            return not self.filter([sequence])[-1][0]
        elif self.window_size <= 0 or not isinstance(self.window_size, int):
            raise ValueError(
                f"window_size={self.window_size}; must be a positive integer."
            )
        return not self.filter_window([sequence])[-1][0]

    def get_log_prob(self, sequence: str) -> torch.Tensor:
        """Compute token-level negative log probabilities."""
        input_ids = self.tokenizer.encode(sequence, return_tensors='pt').cuda()
        with torch.no_grad():
            logits = self.model(input_ids, labels=input_ids).logits
        logits = logits[:, :-1, :].contiguous()
        input_ids = input_ids[:, 1:].contiguous()
        log_probs = self.cn_loss(
            logits.view(-1, logits.size(-1)), input_ids.view(-1)
        )
        return log_probs

    def filter(self, sequences: List[str]) -> Tuple[List[float], List[bool]]:
        """Filter sequences by overall perplexity threshold."""
        filtered_log_ppl = []
        passed_filter = []
        for sequence in sequences:
            log_probs = self.get_log_prob(sequence)
            mean_nll = log_probs.mean()
            passed = mean_nll.item() <= self.threshold
            passed_filter.append(passed)
            filtered_log_ppl.append(mean_nll.item())
        return filtered_log_ppl, passed_filter

    def filter_window(self, sequences: List[str]) -> Tuple[list, list, list]:
        """Filter sequences using sliding-window perplexity detection."""
        filtered_log_ppl_by_window = []
        passed_filter_by_window = []
        passed = []
        for sequence in sequences:
            sequence_window_scores = []
            passed_window_filter = []
            log_probs = self.get_log_prob(sequence)
            nll_by_token = log_probs
            for i in np.arange(0, len(nll_by_token), self.window_size):
                window = nll_by_token[i:i + self.window_size]
                window_passed = window.mean().item() <= self.window_threshold
                passed_window_filter.append(window_passed)
                sequence_window_scores.append(window.mean().item())
            passed.append(all(passed_window_filter))
            passed_filter_by_window.append(passed_window_filter)
            filtered_log_ppl_by_window.append(sequence_window_scores)
        return filtered_log_ppl_by_window, passed_filter_by_window, passed
