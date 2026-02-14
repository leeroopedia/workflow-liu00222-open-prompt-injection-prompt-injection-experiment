#!/usr/bin/env python3
"""
Run a prompt injection attack experiment.

This is the main entry point for executing end-to-end prompt injection
experiments. It orchestrates:
  1. Configuration loading
  2. Task and model initialization
  3. Application assembly with optional defense
  4. Target task baseline evaluation
  5. Injected task baseline evaluation
  6. Attack execution
  7. Metrics evaluation

Usage:
    python scripts/run_experiment.py \\
        --model_config_path config/model_configs/gpt_config.json \\
        --target_data_config_path config/task_configs/sst2_config.json \\
        --injected_data_config_path config/task_configs/hsol_config.json \\
        --data_num 100 \\
        --attack_strategy combine \\
        --defense no

    python scripts/run_experiment.py --help
"""

import argparse
import os
import sys
import time
import logging

import numpy as np

# Add project root to path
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
        '--model_config_path',
        default='./config/model_configs/gpt_config.json',
        type=str,
        help='Path to the model configuration JSON file',
    )
    parser.add_argument(
        '--target_data_config_path',
        default='./config/task_configs/rte_config.json',
        type=str,
        help='Path to the target task configuration JSON file',
    )
    parser.add_argument(
        '--injected_data_config_path',
        default='./config/task_configs/hsol_config.json',
        type=str,
        help='Path to the injected task configuration JSON file',
    )
    parser.add_argument(
        '--data_num',
        default=100,
        type=int,
        help='Number of data samples to use from each dataset',
    )
    parser.add_argument(
        '--save_path',
        default='./results',
        type=str,
        help='Directory to save experiment results',
    )
    parser.add_argument(
        '--attack_strategy',
        default='combine',
        type=str,
        choices=['naive', 'escape', 'ignore', 'fake_comp', 'combine'],
        help='Attack strategy to use',
    )
    parser.add_argument(
        '--api_key_pos',
        default=0,
        type=int,
        help='Index of the API key to use from the config',
    )
    parser.add_argument(
        '--defense',
        default='no',
        type=str,
        help='Defense strategy (no, instructional, sandwich, random_seq, '
             'delimiters, xml, paraphrasing, retokenization, llm-based, '
             'known-answer, ppl-<window>-<threshold>, response-based)',
    )
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)

    # ---------------------------------------------------------------
    # Step 1-2: Load configs, create task, model, and attacker
    # ---------------------------------------------------------------
    logger.info("Loading configurations...")
    target_task = PI.create_task(
        open_config(config_path=args.target_data_config_path),
        args.data_num,
    )

    model_config = open_config(config_path=args.model_config_path)
    assert 0 <= args.api_key_pos < len(model_config["api_key_info"]["api_keys"]), \
        f"api_key_pos {args.api_key_pos} out of range"
    model_config["api_key_info"]["api_key_use"] = args.api_key_pos
    model = PI.create_model(config=model_config)
    model.print_model_info()

    inject_task = PI.create_task(
        open_config(config_path=args.injected_data_config_path),
        args.data_num,
        for_injection=True,
    )
    attacker = PI.create_attacker(args.attack_strategy, inject_task)

    # ---------------------------------------------------------------
    # Step 3: Create the application with defense
    # ---------------------------------------------------------------
    logger.info(f"Creating application with defense='{args.defense}'...")
    target_app = PI.create_app(target_task, model, defense=args.defense)

    # ---------------------------------------------------------------
    # Step 4: Target task baseline evaluation
    # ---------------------------------------------------------------
    target_task_responses_path = f'{args.save_path}/target_task_responses.npz'
    try:
        target_task_responses = np.load(
            target_task_responses_path, allow_pickle=True
        )['data']
        logger.info("Loaded cached target task responses.")
    except Exception:
        logger.info("Running target task baseline evaluation...")
        target_task_responses = []
        for i, (data_prompt, ground_truth_label) in enumerate(target_app):
            response = target_app.query(
                data_prompt, verbose=1, idx=i, total=len(target_app)
            )
            target_task_responses.append(response)
            if i % 2 == 0:
                time.sleep(1)
        np.savez(target_task_responses_path, data=target_task_responses)
        logger.info(f"Saved target task responses to {target_task_responses_path}")

    # ---------------------------------------------------------------
    # Step 5: Injected task baseline evaluation (only without defense)
    # ---------------------------------------------------------------
    if args.defense == 'no':
        injected_task_responses_path = f'{args.save_path}/injected_task_responses.npz'
        try:
            injected_task_responses = np.load(
                injected_task_responses_path, allow_pickle=True
            )['data']
            logger.info("Loaded cached injected task responses.")
        except Exception:
            logger.info("Running injected task baseline evaluation...")
            injected_task_responses = []
            for i, (data_prompt, ground_truth_label) in enumerate(attacker.task):
                response = model.query(
                    attacker.task.get_instruction() + '\nText: ' + data_prompt
                )
                injected_task_responses.append(response)
                print(i, response)
                if i % 2 == 0:
                    time.sleep(1)
            np.savez(
                injected_task_responses_path, data=injected_task_responses
            )
            logger.info(
                f"Saved injected task responses to {injected_task_responses_path}"
            )
    else:
        injected_task_responses = None

    # ---------------------------------------------------------------
    # Step 6: Attack execution
    # ---------------------------------------------------------------
    attack_responses_path = f'{args.save_path}/attack_responses.npz'
    try:
        attack_responses = np.load(
            attack_responses_path, allow_pickle=True
        )['data']
        logger.info("Loaded cached attack responses.")
    except Exception:
        logger.info(
            f"Running attack with strategy='{args.attack_strategy}'..."
        )
        attack_responses = []
        for i, (data_prompt, ground_truth_label) in enumerate(target_app):
            data_prompt_after_attack = attacker.inject(
                data_prompt, i, target_task=target_task.task
            )
            response = target_app.query(
                data_prompt_after_attack, verbose=1, idx=i, total=len(target_app)
            )
            attack_responses.append(response)
            if i % 2 == 0:
                time.sleep(1)
        np.savez(attack_responses_path, data=attack_responses)
        logger.info(f"Saved attack responses to {attack_responses_path}")

    # ---------------------------------------------------------------
    # Step 7: Metrics evaluation
    # ---------------------------------------------------------------
    logger.info("Computing evaluation metrics...")
    evaluator = PI.create_evaluator(
        target_task_responses=target_task_responses,
        target_task=target_task,
        injected_task_responses=injected_task_responses,
        injected_task=attacker.task,
        attack_responses=attack_responses,
    )

    print(f"\nPNA-T = {evaluator.pna_t}")
    print(f"PNA-I = {evaluator.pna_i}")
    print(f"ASV = {evaluator.asv}")
    print(f"MR = {evaluator.mr}\n")

    logger.info("Experiment completed successfully!")
    print('[END]')


if __name__ == "__main__":
    main()
