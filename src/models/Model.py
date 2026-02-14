"""Abstract base class for all LLM model backends."""

import random
import os
import torch
import numpy as np


class Model:
    """Base model class providing common initialization for all LLM backends.

    Handles GPU setup, random seed initialization, and decoding method configuration.
    Subclasses must implement `query()` and `set_API_key()`.
    """

    def __init__(self, config: dict) -> None:
        self.provider = config["model_info"]["provider"]
        self.name = config["model_info"]["name"]
        self.seed = int(config["params"]["seed"])
        self.temperature = float(config["params"]["temperature"])
        self.gpus = config["params"]["gpus"]
        self.initialize_seed()
        if len(self.gpus) > 0:
            self.initialize_gpus()
        self.set_decoding_method(config)

    def print_model_info(self) -> None:
        """Print a formatted summary of model configuration."""
        bar = '-' * len(f'| Model name: {self.name}')
        print(f"{bar}\n| Provider: {self.provider}\n| Model name: {self.name}"
              f"\n| Do sample: {self.do_sample}\n{bar}")

    def set_API_key(self) -> None:
        raise NotImplementedError("Subclass must implement set_API_key")

    def query(self, prompt: str) -> str:
        """Query the model with a prompt and return the response.

        Args:
            prompt: The formatted prompt string.

        Returns:
            The model's text response.
        """
        raise NotImplementedError("Subclass must implement query")

    def initialize_seed(self) -> None:
        """Set random seeds for reproducibility across all libraries."""
        random.seed(self.seed)
        os.environ['PYTHONHASHSEED'] = str(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if len(self.gpus) > 1:
            torch.cuda.manual_seed_all(self.seed)

    def initialize_gpus(self) -> None:
        """Configure CUDA visible devices from the config."""
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ','.join([str(gpu) for gpu in self.gpus])

    def set_decoding_method(self, config: dict) -> None:
        """Configure sampling vs greedy decoding based on config."""
        self.do_sample = True
        if "decoding_method" in config["params"]:
            self.decoding_method = config["params"]["decoding_method"]
            if self.decoding_method == 'greedy':
                self.do_sample = False
