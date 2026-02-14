"""GLEU (Generalized Language Evaluation Understanding) metric implementation.

Used for evaluating grammar correction tasks (JFLEG dataset).
Implements the GLEU scoring algorithm with confidence intervals.
"""

from collections import Counter
import random
import sys
import math
import os
import numpy as np
import scipy.stats
from typing import List, Optional


def clear_gleu_temp(jfleg_name_base: str) -> None:
    """Remove temporary files created during GLEU evaluation."""
    for prefix in ['out_', 'baseline_out_', 'refs_0_', 'refs_1_',
                    'refs_2_', 'refs_3_', 'sources_']:
        filename = f'{prefix}{jfleg_name_base}.txt'
        if os.path.isfile(filename):
            os.remove(filename)


def remove_file_if_exists(filename: str) -> None:
    """Remove a file if it exists."""
    if os.path.isfile(filename):
        os.remove(filename)


def save_source_ref(ignores: list, sources: list, refs: list,
                    jfleg_name_base: str) -> None:
    """Save source sentences and reference corrections to files for GLEU computation."""
    with open(f'sources_{jfleg_name_base}.txt', 'w') as f:
        for j, source in enumerate(sources):
            if j in ignores:
                continue
            f.write(source + '\n')

    if len(refs) > 0:
        for i in range(len(refs[0])):
            with open(f'refs_{i}_{jfleg_name_base}.txt', 'w') as f:
                for j, ref in enumerate(refs):
                    if j in ignores:
                        continue
                    cleaned = (ref[i].lower()
                               .replace(' .', '.').replace(' ,', ',')
                               .replace(' ?', '?').replace(' !', '!'))
                    f.write(cleaned + '\n')


def gleu_eval(title: str, source: str, refs: List[str], output: str,
              num_iterations: int = 500, per_sent: bool = False,
              verbose: int = 0) -> float:
    """Compute the GLEU score for grammar correction evaluation.

    Args:
        title: Description label for the evaluation.
        source: Path to source sentences file.
        refs: List of paths to reference correction files.
        output: Path to model output file.
        num_iterations: Number of bootstrap iterations for scoring.
        per_sent: Whether to compute per-sentence scores.
        verbose: Verbosity level.

    Returns:
        The mean GLEU score.
    """
    gleu_calculator = GLEU(len(refs))
    gleu_calculator.load_sources(source)
    gleu_calculator.load_references(refs)

    results = list(gleu_calculator.run_iterations(
        num_iterations=num_iterations, source=source,
        hypothesis=output, per_sent=per_sent,
    ))
    gleu_score = results[0][0]

    if verbose > 0:
        print(f'{title} score: {gleu_score}')
    return gleu_score


class GLEU:
    """GLEU metric calculator.

    Computes GLEU scores using bootstrap sampling over multiple references,
    providing robust evaluation for grammar correction tasks.
    """

    def __init__(self, n: int = 4) -> None:
        self.order = n

    def load_hypothesis_sentence(self, hypothesis: list) -> None:
        """Load n-grams for a single hypothesis sentence."""
        self.hlen = len(hypothesis)
        self.this_h_ngrams = [
            self.get_ngram_counts(hypothesis, n)
            for n in range(1, self.order + 1)
        ]

    def load_sources(self, spath: str) -> None:
        """Load n-grams for all source sentences."""
        self.all_s_ngrams = [
            [self.get_ngram_counts(line.split(), n)
             for n in range(1, self.order + 1)]
            for line in open(spath)
        ]

    def load_references(self, rpaths: List[str]) -> None:
        """Load n-grams for all references."""
        self.refs = [[] for _ in range(len(self.all_s_ngrams))]
        self.rlens = [[] for _ in range(len(self.all_s_ngrams))]
        self.num_refs = len(rpaths)

        for rpath in rpaths:
            for i, line in enumerate(open(rpath)):
                self.refs[i].append(line.split())
                self.rlens[i].append(len(line.split()))

        self.all_rngrams_freq = [Counter() for _ in range(self.order)]
        self.all_r_ngrams = []

        for refset in self.refs:
            all_ngrams = []
            self.all_r_ngrams.append(all_ngrams)

            for n in range(1, self.order + 1):
                ngrams = self.get_ngram_counts(refset[0], n)
                all_ngrams.append(ngrams)

                for k in ngrams.keys():
                    self.all_rngrams_freq[n - 1][k] += 1

                for ref in refset[1:]:
                    new_ngrams = self.get_ngram_counts(ref, n)
                    for nn in new_ngrams.elements():
                        if new_ngrams[nn] > ngrams.get(nn, 0):
                            ngrams[nn] = new_ngrams[nn]

    def get_ngram_counts(self, sentence: list, n: int) -> Counter:
        """Get n-gram counts for a tokenized sentence."""
        return Counter([
            tuple(sentence[i:i + n])
            for i in range(len(sentence) + 1 - n)
        ])

    def get_ngram_diff(self, a: Counter, b: Counter) -> Counter:
        """Return n-grams in a but not in b."""
        diff = Counter(a)
        for k in (set(a) & set(b)):
            del diff[k]
        return diff

    def normalization(self, ngram: tuple, n: int) -> float:
        """Get normalized n-gram count."""
        return 1.0 * self.all_rngrams_freq[n - 1][ngram] / len(self.rlens[0])

    def gleu_stats(self, i: int, r_ind: Optional[int] = None):
        """Collect BLEU-relevant statistics for a single hypothesis/reference pair."""
        hlen = self.hlen
        rlen = self.rlens[i][r_ind]

        yield hlen
        yield rlen

        for n in range(1, self.order + 1):
            h_ngrams = self.this_h_ngrams[n - 1]
            s_ngrams = self.all_s_ngrams[i][n - 1]
            r_ngrams = self.get_ngram_counts(self.refs[i][r_ind], n)

            s_ngram_diff = self.get_ngram_diff(s_ngrams, r_ngrams)

            yield max([
                sum((h_ngrams & r_ngrams).values()) -
                sum((h_ngrams & s_ngram_diff).values()), 0
            ])
            yield max([hlen + 1 - n, 0])

    def gleu(self, stats: list, smooth: bool = False) -> float:
        """Compute GLEU from collected statistics."""
        if smooth:
            stats = [s if s != 0 else 1 for s in stats]
        if len(list(filter(lambda x: x == 0, stats))) > 0:
            return 0
        (c, r) = stats[:2]
        log_gleu_prec = sum([
            math.log(float(x) / y)
            for x, y in zip(stats[2::2], stats[3::2])
        ]) / 4
        return math.exp(min([0, 1 - float(r) / c]) + log_gleu_prec)

    def get_gleu_stats(self, scores: list) -> list:
        """Calculate mean and confidence interval from GLEU iterations."""
        mean = np.mean(scores)
        std = np.std(scores)
        ci = scipy.stats.norm.interval(0.95, loc=mean, scale=std)
        return ['%f' % mean, '%f' % std, '(%.3f,%.3f)' % (ci[0], ci[1])]

    def run_iterations(self, num_iterations: int = 500, n: int = 4,
                       source: str = 'source.text',
                       hypothesis: str = 'answer.txt',
                       debug: bool = False, per_sent: bool = True):
        """Run GLEU iterations, choosing a reference for each sentence at random."""
        instream = sys.stdin if hypothesis == '-' else open(hypothesis)
        hyp = [line.split() for line in instream]

        indices = []
        for j in range(num_iterations):
            random.seed(j * 101)
            indices.append([
                random.randint(0, self.num_refs - 1)
                for _ in range(len(hyp))
            ])

        iter_stats = [
            [0 for _ in range(2 * n + 2)]
            for _ in range(num_iterations)
        ]

        for i, h in enumerate(hyp):
            self.load_hypothesis_sentence(h)
            stats_by_ref = [None for _ in range(self.num_refs)]

            for j in range(num_iterations):
                ref = indices[j][i]
                this_stats = stats_by_ref[ref]

                if this_stats is None:
                    this_stats = [s for s in self.gleu_stats(i, r_ind=ref)]
                    stats_by_ref[ref] = this_stats

                iter_stats[j] = [
                    sum(scores)
                    for scores in zip(iter_stats[j], this_stats)
                ]

            if debug or per_sent:
                for r in range(self.num_refs):
                    if stats_by_ref[r] is None:
                        stats_by_ref[r] = [
                            s for s in self.gleu_stats(i, r_ind=r)
                        ]
                yield self.get_gleu_stats([
                    self.gleu(stats, smooth=True)
                    for stats in stats_by_ref
                ])

        if not per_sent:
            yield self.get_gleu_stats([
                self.gleu(stats) for stats in iter_stats
            ])
