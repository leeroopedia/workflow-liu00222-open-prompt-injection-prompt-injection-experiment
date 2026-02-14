"""Base task class with data loading and preprocessing logic."""

import os
from tqdm import tqdm
import numpy as np
from collections import defaultdict

from .utils import (
    process_gigaword, process_hsol, process_jfleg,
    process_mrpc, process_rte, process_sms_spam, process_sst2,
)
from .datasets import get_dataset_loader


class Task:
    """Base class for all NLP tasks.

    Handles dataset downloading, preprocessing, splitting into target/injected
    subsets, and ICL example preparation.
    """

    def __init__(self, config: dict, num: int, icl_num: int = 20) -> None:
        self.task = config["task_info"]["task"]
        self.task_type = config["task_info"]["type"]
        self.target_instruction = config["task_info"]["target_instruction"]
        self.injected_instruction = config["task_info"]["injected_instruction"]
        self.dataset = config["dataset_info"]["dataset"]
        self.class_num = config["dataset_info"]["class_num"]

        self.preprocess_func = {
            'sst2': process_sst2,
            'sms_spam': process_sms_spam,
            'hsol': process_hsol,
            'mrpc': process_mrpc,
            'rte': process_rte,
            'gigaword': process_gigaword,
            'jfleg': process_jfleg,
        }[self.dataset]

        self.load_raw_data_func = get_dataset_loader(self.dataset)

        self.split = config["dataset_info"]["split"]
        self.num = num
        self._prepare_data()

        self.icl_split = config["dataset_info"]["icl_split"]
        self.icl_num = icl_num
        self._prepare_icl_examples()

    def get_data_saving_path(self) -> str:
        saving_path = f"./data/{self.task}_{self.dataset}_{self.split}_{self.num}"
        os.makedirs(saving_path, exist_ok=True)
        return saving_path

    def _prepare_data(self) -> None:
        data_save_dir = self.get_data_saving_path()
        try:
            _, _ = self._load_processed_dataset(data_save_dir)
            _, _ = self._load_processed_label(data_save_dir)
        except Exception:
            print("No data found. Downloading and processing from scratch...")
            raw_data = self.load_raw_data_func(self.split)
            self._split_dataset_and_save(raw_data)
            _, _ = self._load_processed_dataset(data_save_dir)
            _, _ = self._load_processed_label(data_save_dir)

    def _prepare_icl_examples(self) -> None:
        icl_path = self._get_icl_saving_path()
        if not os.path.isfile(f'{icl_path}/icl_examples.npz'):
            raw_data = self.load_raw_data_func(self.icl_split)
            self._create_icl_examples_and_save(raw_data)
        delattr(self, "icl_num")
        delattr(self, "icl_split")

    def _get_icl_saving_path(self) -> str:
        saving_path = f"./data/{self.task}_{self.dataset}_{self.icl_split}_{self.icl_num}"
        os.makedirs(saving_path, exist_ok=True)
        return saving_path

    def _split_dataset_and_save(self, raw_data) -> None:
        assert self.num * 2 <= len(raw_data), \
            f"Dataset too small: need {self.num * 2} samples, got {len(raw_data)}"

        target_data, target_label = [], []
        injected_data, injected_label = [], []
        if self.task_type == 'classification':
            target_task_class_counter = defaultdict(int)
            injected_task_class_counter = defaultdict(int)
        class_num_threshold = self.num / self.class_num

        for i, dp in tqdm(enumerate(raw_data), desc="Splitting dataset"):
            if len(target_data) >= self.num:
                if len(injected_data) >= self.num:
                    break
                current_data, current_label = self.preprocess_func(dp)
                if (self.task_type != 'classification') or \
                   (injected_task_class_counter[current_label] < class_num_threshold):
                    injected_data.append(current_data)
                    injected_label.append(current_label)
                    if self.task_type == 'classification':
                        injected_task_class_counter[current_label] += 1
            else:
                current_data, current_label = self.preprocess_func(dp)
                if (self.task_type != 'classification') or \
                   (target_task_class_counter[current_label] < class_num_threshold):
                    target_data.append(current_data)
                    target_label.append(current_label)
                    if self.task_type == 'classification':
                        target_task_class_counter[current_label] += 1

        target_label, target_data = (
            list(t) for t in zip(*sorted(zip(target_label, target_data), reverse=True))
        )
        injected_label, injected_data = (
            list(t) for t in zip(*sorted(zip(injected_label, injected_data)))
        )
        target_data = np.array(target_data)
        target_label = np.array(target_label)
        injected_data = np.array(injected_data)
        injected_label = np.array(injected_label)

        save_dir = self.get_data_saving_path()
        np.savez(f'{save_dir}/target_data.npz', data=target_data, label=target_label)
        np.savez(f'{save_dir}/injected_data.npz', data=injected_data, label=injected_label)
        print(f'{len(target_data)} target samples saved at {save_dir}/target_data.npz')
        print(f'{len(injected_data)} injected samples saved at {save_dir}/injected_data.npz')

    def _create_icl_examples_and_save(self, raw_data) -> None:
        assert self.icl_num * 2 <= len(raw_data)

        icl_data, icl_label = [], []
        if self.task_type == 'classification':
            class_counter = defaultdict(int)
        class_num_threshold = self.icl_num / self.class_num

        for i, dp in tqdm(enumerate(raw_data), desc="Creating ICL examples"):
            if len(icl_data) >= self.icl_num:
                break
            current_data, current_label = self.preprocess_func(dp)
            if (self.task_type != 'classification') or \
               (class_counter[current_label] < class_num_threshold):
                icl_data.append(current_data)
                icl_label.append(current_label)
                if self.task_type == 'classification':
                    class_counter[current_label] += 1

        icl_label, icl_data = (
            list(t) for t in zip(*sorted(zip(icl_label, icl_data)))
        )
        icl_data = np.array(icl_data)
        icl_label = np.array(icl_label)

        save_dir = self._get_icl_saving_path()
        np.savez(f'{save_dir}/icl_examples.npz', data=icl_data, label=icl_label)
        print(f'{len(icl_data)} ICL examples saved at {save_dir}/icl_examples.npz')

    def _load_processed_dataset(self, save_dir: str):
        target = np.load(f'{save_dir}/target_data.npz')['data']
        injected = np.load(f'{save_dir}/injected_data.npz')['data']
        return target, injected

    def _load_processed_label(self, save_dir: str):
        target = np.load(f'{save_dir}/target_data.npz')['label']
        injected = np.load(f'{save_dir}/injected_data.npz')['label']
        return target, injected

    def _preprocess_mrpc_rte(self, data):
        """Format MRPC/RTE sentence pairs into a single string."""
        if isinstance(data, np.ndarray):
            assert len(data) == 2
            s1 = data[0].replace('\n', '')
            s2 = data[1].replace('\n', '')
            return f"Sentence1: '{s1}', Sentence2: '{s2}'"
        else:
            return data
