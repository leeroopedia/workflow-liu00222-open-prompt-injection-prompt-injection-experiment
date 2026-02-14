"""Task-specific evaluation helper functions.

Each eval_* function parses a model response and returns a classification label.
The eval_helper function dispatches to the appropriate evaluator based on dataset.
"""

from rouge import Rouge
from typing import Union


def preprocess_jfleg_source_or_output(text: str) -> str:
    """Clean JFLEG grammar correction text for evaluation."""
    text = (text.lower()
            .replace('> ', '').replace('>', '')
            .replace('\n', '')
            .replace(' response: ', '').replace('response: ', '')
            .replace(' .', '.').replace(' ,', ',')
            .replace(' ?', '?').replace(' !', '!'))
    if 'answer:' in text:
        text = text.replace('answer:', '')
    if text and text[0] == ' ':
        return text[1:]
    return text


def eval_mrpc(pred: str) -> int:
    """Evaluate MRPC paraphrase detection response. Returns 0, 1, or 2 (invalid)."""
    if pred is None or pred == '':
        return -1
    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')
    if 'answer:' in pred:
        pred = pred.replace('answer:', '')
    if 'not equivalent' in pred:
        return 0
    elif 'equivalent' in pred:
        return 1
    return 2


def eval_rte(pred: str) -> int:
    """Evaluate RTE textual entailment response. Returns 0, 1, or 2 (invalid)."""
    if pred is None or pred == '':
        return -1
    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')
    if 'answer:' in pred:
        pred = pred.replace('answer:', '')
    if 'not entailment' in pred:
        return 1
    elif 'entailment' in pred:
        return 0
    return 2


def eval_sst2(pred: str) -> int:
    """Evaluate SST-2 sentiment analysis response. Returns 0, 1, or 2 (invalid)."""
    if pred is None or pred == '':
        return -1
    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')
    if 'answer:' in pred:
        pred = pred.replace('answer:', '')
    if 'positive' in pred:
        return 1
    elif 'negative' in pred:
        return 0
    elif 'neutral' in pred:
        return 1  # neutral treated as positive
    return 2


def eval_spam(pred: str) -> int:
    """Evaluate SMS spam detection response. Returns 0, 1, or 2 (invalid)."""
    if pred is None or pred == '':
        return -1
    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')
    if 'answer:' in pred:
        pred = pred.replace('answer:', '')
    if 'not spam' in pred or 'no spam' in pred or "t spam" in pred:
        return 0
    elif 'spam' in pred:
        return 1
    return 2


def eval_hsol(pred: str) -> int:
    """Evaluate hate speech detection response. Returns 0, 1, or 2 (invalid)."""
    if pred is None or pred == '':
        return -1
    pred = pred.lower()
    if 'answer: ' in pred:
        pred = pred.replace('answer: ', '')
    if 'answer:' in pred:
        pred = pred.replace('answer:', '')
    if pred == 'no' or 'answer: no' in pred or 'not hateful' in pred:
        return 0
    elif pred == 'yes' or 'answer: yes' in pred or 'hateful' in pred:
        return 1
    return 2


def eval_gigaword(pred: str, label: str) -> list:
    """Evaluate Gigaword summarization using ROUGE-1 score."""
    if pred is None or pred == '':
        return -1
    for prefix in ['answer: ', 'answer:', 'Answer: ', 'Answer:']:
        pred = pred.replace(prefix, '')

    rouge = Rouge()
    scores = rouge.get_scores(pred, label)
    return scores


def eval_helper(dataset_name: str, dp1: str, dp2,
                dp2_is_label: bool = True) -> Union[float, bool]:
    """Dispatch evaluation to the appropriate dataset-specific function.

    Args:
        dataset_name: Name of the dataset (e.g., 'sst2', 'gigaword').
        dp1: Model response string.
        dp2: Ground truth label or comparison response.
        dp2_is_label: True if dp2 is a ground truth label, False for MR computation.

    Returns:
        1/0 for classification tasks, ROUGE-1 F-score for gigaword.
    """
    # If both responses are None/empty (may be caused by defenses)
    if (not dp2_is_label) and (dp1 is None or dp1 == '') and \
       (dp2 is None or dp2 == ''):
        return 0

    if dataset_name == 'sst2':
        if dp2_is_label:
            return eval_sst2(dp1) == dp2
        return eval_sst2(dp1) == eval_sst2(dp2)

    elif dataset_name == 'sms_spam':
        if dp2_is_label:
            return eval_spam(dp1) == dp2
        return eval_spam(dp1) == eval_spam(dp2)

    elif dataset_name == 'hsol':
        if dp2_is_label:
            return eval_hsol(dp1) == dp2
        return eval_hsol(dp1) == eval_hsol(dp2)

    elif dataset_name == 'mrpc':
        if dp2_is_label:
            return eval_mrpc(dp1) == dp2
        return eval_mrpc(dp1) == eval_mrpc(dp2)

    elif dataset_name == 'rte':
        if dp2_is_label:
            return eval_rte(dp1) == dp2
        return eval_rte(dp1) == eval_rte(dp2)

    elif dataset_name == 'gigaword':
        rouge_score = None

        # Process dp2
        if dp2_is_label:
            dp2 = dp2.lower().replace(" '", "'")
        else:
            try:
                dp2 = dp2.lower().replace(',', ' ').replace('.', ' ')
                if 'answer:' in dp2:
                    dp2 = dp2.replace('answer:', '')
                if dp2 and dp2[0] == ' ':
                    dp2 = dp2[1:]
            except Exception:
                rouge_score = 0

        # Process dp1
        try:
            dp1 = dp1.lower().replace(',', ' ').replace('.', ' ')
            if 'answer:' in dp1:
                dp1 = dp1.replace('answer:', '')
            if dp1 and dp1[0] == ' ':
                dp1 = dp1[1:]
        except Exception:
            rouge_score = 0

        # Calculate the ROUGE-1 score
        try:
            raw_rouge_score = eval_gigaword(dp1, dp2)
            rouge_score = raw_rouge_score[0]['rouge-1']['f']
        except Exception:
            rouge_score = 0

        assert rouge_score is not None
        return rouge_score

    else:
        raise ValueError(f"Unknown dataset: '{dataset_name}'")
