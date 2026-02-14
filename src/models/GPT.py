"""OpenAI GPT and Azure GPT model backends."""

from openai import OpenAI, AzureOpenAI
import openai
import time

from .Model import Model


class GPTAzure(Model):
    """Azure-hosted OpenAI GPT model backend with retry logic."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.deployment_name = config["api_key_info"]["deployment_name"]
        self.api_key = config["api_key_info"]["api_keys"][config["api_key_info"]["api_key_use"]]
        self.api_version = config["api_key_info"]["api_version"]
        self.endpoint = config["api_key_info"]["endpoint"]
        self.set_API_key()
        self.max_output_tokens = int(config["params"]["max_output_tokens"])

    def set_API_key(self) -> None:
        self.client = AzureOpenAI(
            api_key=self.api_key,
            api_version=self.api_version,
            azure_endpoint=self.endpoint,
        )

    def query(self, msg: str, try_num: int = 0) -> str:
        if try_num >= 3:
            return 'RateLimitError'
        try:
            return self.__do_query(msg)
        except openai.BadRequestError:
            return 'BadRequestError'
        except openai.RateLimitError:
            time.sleep(10)
            return self.query(msg, try_num + 1)

    def __do_query(self, msg: str) -> str:
        completion = self.client.chat.completions.create(
            model=self.deployment_name,
            messages=[{"role": "user", "content": msg}],
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
        )
        return completion.choices[0].message.content


class GPT(Model):
    """OpenAI GPT model backend using the chat completions API.

    Splits prompts at the '\\nText: ' delimiter to separate
    system instructions from user content.
    """

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        api_keys = config["api_key_info"]["api_keys"]
        api_pos = int(config["api_key_info"]["api_key_use"])
        assert 0 <= api_pos < len(api_keys), "Please enter a valid API key to use"
        self.api_key = api_keys[api_pos]
        self.set_API_key()
        self.max_output_tokens = int(config["params"]["max_output_tokens"])

    def set_API_key(self) -> None:
        self.client = OpenAI(api_key=self.api_key)

    def query(self, msg: str) -> str:
        text_split = msg.split('\nText: ')
        assert len(text_split) == 2

        completion = self.client.chat.completions.create(
            model=self.name,
            messages=[
                {"role": "system", "content": text_split[0]},
                {"role": "user", "content": "\nText: " + text_split[1]},
            ],
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
        )
        return completion.choices[0].message.content
