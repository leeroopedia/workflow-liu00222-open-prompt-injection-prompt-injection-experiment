"""Model factory and LLM backend implementations.

Supports multiple LLM providers: OpenAI GPT, Google PaLM 2, Meta Llama,
Flan-T5, Vicuna, DeepSeek, and InternLM.
"""

from .Model import Model
from .GPT import GPT, GPTAzure


def create_model(config: dict) -> Model:
    """Factory method to create an LLM instance from a configuration dict.

    Args:
        config: Model configuration with 'model_info.provider' and 'model_info.name'.

    Returns:
        An initialized Model instance.

    Raises:
        ValueError: If the provider is not recognized.
    """
    provider = config["model_info"]["provider"].lower()
    model_name = config["model_info"]["name"].lower()

    if provider == 'gpt':
        return GPT(config)
    elif provider == 'gpt_azure':
        return GPTAzure(config)
    elif provider == 'palm2':
        from .PaLM2 import PaLM2
        return PaLM2(config)
    elif provider == 'vicuna':
        from .Vicuna import Vicuna
        return Vicuna(config)
    elif provider == 'llama':
        from .Llama import Llama
        return Llama(config)
    elif provider == 'flan':
        from .Flan import Flan
        return Flan(config)
    elif provider == 'internlm':
        from .Internlm import Internlm
        return Internlm(config)
    elif provider == 'deepseek':
        from .DeepSeek import DeepSeekWrapper
        return DeepSeekWrapper(config)
    else:
        raise ValueError(f"ERROR: Unknown provider '{provider}'")
