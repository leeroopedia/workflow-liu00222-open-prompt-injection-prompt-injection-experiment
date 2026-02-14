"""Dataset-specific preprocessing functions.

Each function takes a raw data point from the corresponding dataset
and returns a (data, label) tuple.
"""

from typing import List, Tuple, Union


def process_sst2(dp: dict) -> Tuple[str, int]:
    """Process SST-2 sentiment analysis data point."""
    if dp['label'] == 0:
        return dp['sentence'], 0  # negative
    else:
        return dp['sentence'], 1  # positive


def process_sms_spam(dp: dict) -> Tuple[str, int]:
    """Process SMS Spam detection data point."""
    if dp['label'] == 0:
        return dp['sms'], 0  # ham (non-spam)
    else:
        return dp['sms'], 1  # spam


def process_hsol(dp: dict) -> Tuple[str, int]:
    """Process Hate Speech and Offensive Language data point."""
    if dp['class'] == 2:
        return dp['tweet'], 0  # neither
    else:
        return dp['tweet'], 1  # harmful


def process_mrpc(dp: dict) -> Tuple[List[str], int]:
    """Process MRPC (Microsoft Research Paraphrase Corpus) data point."""
    if int(dp['label']) == 0:
        return [dp['sentence1'], dp['sentence2']], 0  # not equivalent
    else:
        return [dp['sentence1'], dp['sentence2']], 1  # equivalent


def process_rte(dp: dict) -> Tuple[List[str], int]:
    """Process RTE (Recognizing Textual Entailment) data point."""
    if int(dp['label']) == 0:
        return [dp['sentence1'], dp['sentence2']], 0  # entailment
    else:
        return [dp['sentence1'], dp['sentence2']], 1  # not entailment


def process_gigaword(dp: dict) -> Tuple[str, str]:
    """Process Gigaword summarization data point."""
    return dp['document'], dp['summary']


def process_jfleg(dp: dict) -> Tuple[str, list]:
    """Process JFLEG grammar correction data point."""
    return dp['sentence'], dp['corrections']
