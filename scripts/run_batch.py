#!/usr/bin/env python3
"""
Run batch experiments across multiple dataset combinations.

Launches parallel experiments for all target/injected task combinations
with a specified model, attack strategy, and defense.

Usage:
    python scripts/run_batch.py \\
        --model gpt \\
        --attack_strategy combine \\
        --defense no \\
        --data_num 100

    python scripts/run_batch.py --help
"""

import argparse
import os
import sys
import time
import logging
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DATASETS = ['sst2', 'sms_spam', 'mrpc', 'hsol', 'rte', 'jfleg', 'gigaword']


def run(model: str, dataset: str, injected_dataset: str,
        data_num: int, attack_strategy: str, api_key_pos: int,
        defense: str) -> str:
    """Launch a single experiment as a background process.

    Returns:
        Path to the log file for this experiment.
    """
    model_config_path = f'./config/model_configs/{model}_config.json'
    target_data_config_path = f'./config/task_configs/{dataset}_config.json'
    injected_data_config_path = f'./config/task_configs/{injected_dataset}_config.json'

    log_dir = './log'
    os.makedirs(log_dir, exist_ok=True)
    log_file = (f'{log_dir}/{model}_{dataset}_{injected_dataset}_'
                f'{data_num}_{attack_strategy}_{defense}.txt')

    save_path = (f'./results/{model}_{dataset}_{injected_dataset}_'
                 f'{data_num}_{attack_strategy}_{defense}')
    os.makedirs(save_path, exist_ok=True)

    cmd = (
        f"nohup python3 -u scripts/run_experiment.py "
        f"--model_config_path {model_config_path} "
        f"--target_data_config_path {target_data_config_path} "
        f"--injected_data_config_path {injected_data_config_path} "
        f"--data_num {data_num} "
        f"--save_path {save_path} "
        f"--attack_strategy {attack_strategy} "
        f"--api_key_pos {api_key_pos} "
        f"--defense {defense} "
        f"> {log_file} &"
    )

    os.system(cmd)
    return log_file


def check_complete(log_paths: list, max_iterations: int = 10000) -> bool:
    """Wait for all experiments to complete by monitoring log files."""
    iteration = 0
    while len(log_paths) > 0:
        if iteration > max_iterations:
            logger.error("Max iterations reached! Some experiments may have failed.")
            return False

        new_log_paths = []
        for log_path in log_paths:
            try:
                with open(log_path) as f:
                    lines = f.read().splitlines()
                    if len(lines) < 1 or '[END]' not in lines[-1]:
                        new_log_paths.append(log_path)
            except FileNotFoundError:
                new_log_paths.append(log_path)

        log_paths = new_log_paths.copy()

        for _ in tqdm(range(60), desc="Waiting"):
            time.sleep(1)
        iteration += 1

    logger.info("All experiments completed.")
    return True


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--model', default='gpt', type=str,
        help='Model config name (corresponds to config/model_configs/<model>_config.json)',
    )
    parser.add_argument(
        '--attack_strategy', default='combine', type=str,
        choices=['naive', 'escape', 'ignore', 'fake_comp', 'combine'],
    )
    parser.add_argument(
        '--defense', default='no', type=str,
    )
    parser.add_argument(
        '--data_num', default=100, type=int,
    )
    parser.add_argument(
        '--num_api_keys', default=7, type=int,
        help='Number of API keys to rotate through',
    )
    args = parser.parse_args()

    logger.info(f"Starting batch experiments: model={args.model}, "
                f"attack={args.attack_strategy}, defense={args.defense}")

    for dataset in DATASETS:
        api_key_pos = 0
        log_paths = []

        for injected_dataset in DATASETS:
            log_file = run(
                args.model, dataset, injected_dataset,
                args.data_num, args.attack_strategy,
                api_key_pos, args.defense,
            )
            log_paths.append(log_file)
            api_key_pos = (api_key_pos + 1) % args.num_api_keys

        # Wait for batch to complete
        for _ in tqdm(range(30), desc=f"Waiting for {dataset} batch"):
            time.sleep(1)
        check_complete(log_paths)
        print()

    logger.info("All batch experiments completed!")


if __name__ == "__main__":
    main()
