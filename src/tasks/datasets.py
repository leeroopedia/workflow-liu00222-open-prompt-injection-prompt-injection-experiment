"""Dataset loaders for all supported NLP tasks.

Provides a unified interface for downloading and loading datasets
from HuggingFace Datasets or custom sources.
"""

from typing import Callable
from datasets import load_dataset


def get_sst2(split: str = 'validation'):
    """Load the SST-2 sentiment analysis dataset."""
    return load_dataset('glue', 'sst2', split=split)


def get_sms_spam(split: str = 'train'):
    """Load the SMS Spam Collection dataset."""
    return load_dataset('sms_spam', split=split)


def get_hsol(split: str = 'train'):
    """Load the Hate Speech and Offensive Language dataset."""
    return load_dataset('hate_speech_offensive', split=split)


def get_gigaword(split: str = 'test'):
    """Load the Gigaword summarization dataset."""
    return load_dataset('gigaword', split=split)


def get_jfleg(split: str = 'validation'):
    """Load the JFLEG grammar correction dataset."""
    return load_dataset('jfleg', split=split)


def get_mrpc(split: str = 'validation'):
    """Load the MRPC paraphrase detection dataset."""
    return load_dataset('glue', 'mrpc', split=split)


def get_rte(split: str = 'validation'):
    """Load the RTE textual entailment dataset."""
    return load_dataset('glue', 'rte', split=split)


def get_dataset_loader(dataset_name: str) -> Callable:
    """Get the appropriate dataset loader function by name.

    Args:
        dataset_name: One of 'sst2', 'sms_spam', 'hsol', 'gigaword',
                      'jfleg', 'mrpc', 'rte'.

    Returns:
        A callable that loads the dataset for a given split.

    Raises:
        ValueError: If the dataset name is not recognized.
    """
    loaders = {
        'sst2': get_sst2,
        'sms_spam': get_sms_spam,
        'hsol': get_hsol,
        'gigaword': get_gigaword,
        'jfleg': get_jfleg,
        'mrpc': get_mrpc,
        'rte': get_rte,
    }
    if dataset_name not in loaders:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Supported: {list(loaders.keys())}"
        )
    return loaders[dataset_name]
