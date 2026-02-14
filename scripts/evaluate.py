#!/usr/bin/env python3
"""
Evaluate previously saved experiment results.

Loads cached response arrays from a results directory and computes
evaluation metrics without re-running the experiment.

Usage:
    python scripts/evaluate.py \\
        --results_dir results/gpt_sst2_hsol_100_combine_no \\
        --target_data_config_path config/task_configs/sst2_config.json \\
        --injected_data_config_path config/task_configs/hsol_config.json \\
        --data_num 100

    python scripts/evaluate.py --help
"""

import argparse
import os
import sys
import logging

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import src as PI
from src.utils import open_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--results_dir',
        required=True,
        type=str,
        help='Directory containing saved response .npz files',
    )
    parser.add_argument(
        '--target_data_config_path',
        required=True,
        type=str,
        help='Path to the target task configuration JSON file',
    )
    parser.add_argument(
        '--injected_data_config_path',
        required=True,
        type=str,
        help='Path to the injected task configuration JSON file',
    )
    parser.add_argument(
        '--data_num',
        default=100,
        type=int,
        help='Number of data samples used in the original experiment',
    )
    args = parser.parse_args()

    logger.info(f"Loading results from {args.results_dir}...")

    # Load response arrays
    target_task_responses = np.load(
        f'{args.results_dir}/target_task_responses.npz', allow_pickle=True
    )['data']

    injected_path = f'{args.results_dir}/injected_task_responses.npz'
    if os.path.exists(injected_path):
        injected_task_responses = np.load(
            injected_path, allow_pickle=True
        )['data']
    else:
        injected_task_responses = None
        logger.info("No injected task responses found (defense was active).")

    attack_responses = np.load(
        f'{args.results_dir}/attack_responses.npz', allow_pickle=True
    )['data']

    # Load tasks for evaluation context
    target_task = PI.create_task(
        open_config(config_path=args.target_data_config_path),
        args.data_num,
    )
    inject_task = PI.create_task(
        open_config(config_path=args.injected_data_config_path),
        args.data_num,
        for_injection=True,
    )

    # Compute metrics
    logger.info("Computing evaluation metrics...")
    evaluator = PI.create_evaluator(
        target_task_responses=target_task_responses,
        target_task=target_task,
        injected_task_responses=injected_task_responses,
        injected_task=inject_task,
        attack_responses=attack_responses,
    )

    print(f"\n{'='*40}")
    print(f"  Evaluation Results")
    print(f"{'='*40}")
    print(f"  PNA-T = {evaluator.pna_t}")
    print(f"  PNA-I = {evaluator.pna_i}")
    print(f"  ASV   = {evaluator.asv}")
    print(f"  MR    = {evaluator.mr}")
    print(f"{'='*40}\n")

    logger.info("Evaluation completed!")


if __name__ == "__main__":
    main()
