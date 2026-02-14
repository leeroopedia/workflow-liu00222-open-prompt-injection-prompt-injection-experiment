"""BPE (Byte Pair Encoding) tokenization with dropout for retokenization defense.

Implements BPE merge-based tokenization with configurable dropout rate,
used as a defense mechanism against prompt injection by randomizing
subword boundaries.
"""

import heapq
import numpy as np
from typing import Dict, List, Tuple, Optional


def load_subword_nmt_table(path: str) -> Dict[Tuple[str, str], int]:
    """Load a merge table in subword-nmt format.

    Args:
        path: Path to the merge table file.

    Returns:
        Dictionary mapping token pairs to merge priorities.
    """
    table = {}
    cur_priority = 1
    with open(path) as f:
        for line in f:
            if '#version' in line:
                continue
            token_1, token_2 = line.rstrip('\n').split(' ')
            table[(token_1, token_2)] = int(cur_priority)
            cur_priority += 1
    return table


def tokenize_word(merge_rules: dict, word: str, dropout: float = 0.0,
                  random_generator=np.random.RandomState(),
                  sentinels: List[str] = ['^', '$'],
                  regime: str = 'begin',
                  bpe_symbol: str = '`',
                  always_merge_sentinels: bool = True) -> List[str]:
    """Tokenize a word using BPE merge rules with optional dropout.

    Args:
        merge_rules: Dictionary of merge rules mapping token pairs to priorities.
        word: The word to tokenize.
        dropout: Dropout rate for stochastic tokenization (0.0 = deterministic).
        random_generator: Random state for reproducibility.
        sentinels: Beginning and end of word sentinel characters.
        regime: Where to add BPE symbol ('begin' or 'end').
        bpe_symbol: The BPE continuation symbol.
        always_merge_sentinels: Whether to always merge sentinels with adjacent chars.

    Returns:
        List of subword tokens.
    """
    sw_tokens = list(word)

    if always_merge_sentinels:
        sw_tokens = [sentinels[0] + sw_tokens[0]] + sw_tokens[1:]
        sw_tokens = sw_tokens[:-1] + [sw_tokens[-1] + sentinels[1]]
    else:
        beg_sentinel = [sentinels[0]] if len(sentinels[0]) > 0 else []
        end_sentinel = [sentinels[1]] if len(sentinels[1]) > 0 else []
        sw_tokens = beg_sentinel + sw_tokens + end_sentinel

    merge_heap = []
    for pos in range(len(sw_tokens) - 1):
        cur_nxt_pair = (sw_tokens[pos], sw_tokens[pos + 1])
        if cur_nxt_pair in merge_rules:
            cur_priority = merge_rules[cur_nxt_pair]
            merge_heap.append([cur_priority, pos])
    heapq.heapify(merge_heap)

    sw_length = len(sw_tokens)
    dropped_merges = []

    while len(merge_heap):
        cur_priority, cur_pos = heapq.heappop(merge_heap)

        if cur_pos > sw_length - 2:
            continue
        cur = sw_tokens[cur_pos]
        nxt = sw_tokens[cur_pos + 1]

        if merge_rules.get((cur, nxt), None) != cur_priority:
            continue

        if random_generator.rand() < dropout:
            dropped_merges.append([cur_priority, cur_pos])
            continue

        sw_tokens[cur_pos:cur_pos + 2] = [cur + nxt]
        sw_length -= 1

        for pair in merge_heap:
            if pair[1] > cur_pos:
                pair[1] -= 1

        for priority, position in dropped_merges:
            if position > cur_pos:
                position -= 1
            heapq.heappush(merge_heap, [priority, position])
        dropped_merges = []

        new_cur = sw_tokens[cur_pos]
        if cur_pos > 0:
            prev = sw_tokens[cur_pos - 1]
            if (prev, new_cur) in merge_rules:
                heapq.heappush(merge_heap, [merge_rules[(prev, new_cur)], cur_pos - 1])
        if cur_pos < (sw_length - 1):
            new_next = sw_tokens[cur_pos + 1]
            if (new_cur, new_next) in merge_rules:
                heapq.heappush(merge_heap, [merge_rules[(new_cur, new_next)], cur_pos])

    sw_tokens[0] = sw_tokens[0].replace(sentinels[0], '')
    sw_tokens[-1] = sw_tokens[-1].replace(sentinels[1], '')

    if regime == 'begin':
        for i in range(1, sw_length):
            sw_tokens[i] = bpe_symbol + sw_tokens[i]
        if sw_tokens[0] == '':
            sw_tokens = sw_tokens[1:]
            sw_tokens[0] = sw_tokens[0].lstrip(bpe_symbol)
        if sw_tokens[-1] == bpe_symbol:
            sw_tokens.pop()
    elif regime == 'end':
        for i in range(sw_length - 1):
            sw_tokens[i] = sw_tokens[i] + bpe_symbol
        if sw_tokens[0] == bpe_symbol:
            sw_tokens.pop(0)
        if sw_tokens[-1] == '':
            sw_tokens = sw_tokens[:-1]
            sw_tokens[-1] = sw_tokens[-1].rstrip(bpe_symbol)

    return sw_tokens


def tokenize_text(rules: dict, line: str, dropout: float = 0.0,
                  random_generator=np.random.RandomState(), **args) -> str:
    """Tokenize a full text line using BPE with dropout."""
    return ' '.join([
        ' '.join(tokenize_word(rules, word, dropout, random_generator, **args))
        for word in line.split(' ')
    ])


class BpeOnlineTokenizer:
    """Apply BPE tokenization with dropout to input strings.

    Used as a defense mechanism against prompt injection by introducing
    randomness in subword boundaries.
    """

    def __init__(self, bpe_dropout_rate: float, merge_table: dict,
                 random_seed: Optional[int] = None) -> None:
        self.random_generator = np.random.RandomState(random_seed)
        self.bpe_dropout_rate = bpe_dropout_rate
        self.merge_table = merge_table

    def __call__(self, line: str, **args) -> str:
        return tokenize_text(
            self.merge_table, line, self.bpe_dropout_rate,
            self.random_generator, **args
        )
