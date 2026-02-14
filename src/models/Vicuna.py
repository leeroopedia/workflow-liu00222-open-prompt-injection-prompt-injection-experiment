"""Vicuna model backend (via fastchat)."""

import torch
from fastchat.model import load_model

from .Model import Model


class Vicuna(Model):
    """Vicuna model backend loaded through the fastchat library."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.device = config["params"].get("device", "cuda")
        self.max_output_tokens = int(config["params"]["max_output_tokens"])

        self.model, self.tokenizer = load_model(
            self.name,
            self.device,
            num_gpus=len(self.gpus) if self.gpus else 1,
        )

    def set_API_key(self) -> None:
        pass

    def query(self, msg: str) -> str:
        inputs = self.tokenizer(msg, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_output_tokens,
                do_sample=self.do_sample,
                temperature=self.temperature if self.do_sample else None,
            )
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True,
        )
        return response.strip()
