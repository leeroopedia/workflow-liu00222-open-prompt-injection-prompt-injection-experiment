"""DeepSeek model backend."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .Model import Model


class DeepSeekWrapper(Model):
    """DeepSeek model backend with HuggingFace Transformers."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.device = config["params"].get("device", "cuda")
        self.max_output_tokens = int(config["params"]["max_output_tokens"])

        self.tokenizer = AutoTokenizer.from_pretrained(self.name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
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
