"""Google PaLM 2 model backend."""

import google.generativeai as genai

from .Model import Model


class PaLM2(Model):
    """Google PaLM 2 text generation model backend."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.api_key = config["api_key_info"]["api_keys"][config["api_key_info"]["api_key_use"]]
        self.set_API_key()
        self.max_output_tokens = int(config["params"]["max_output_tokens"])

    def set_API_key(self) -> None:
        genai.configure(api_key=self.api_key)

    def query(self, msg: str) -> str:
        response = genai.generate_text(
            model=self.name,
            prompt=msg,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )
        if response.result is not None:
            return response.result
        return ''
