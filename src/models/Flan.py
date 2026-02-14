"""Google Flan-T5 model backend."""

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .Model import Model


class Flan(Model):
    """Flan-T5 seq2seq model backend."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.device = config["params"].get("device", "cuda")
        self.max_output_tokens = int(config["params"]["max_output_tokens"])

        self.tokenizer = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.name,
            torch_dtype=torch.float16,
            device_map="auto",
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
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
