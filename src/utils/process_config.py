"""Configuration file loading and display utilities."""

import json
from typing import Union


def open_config(config_path: str) -> dict:
    """Load a JSON configuration file.

    Args:
        config_path: Path to the JSON configuration file.

    Returns:
        Parsed configuration as a dictionary.
    """
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def print_config(config: Union[str, dict], sort: bool = False, indents: int = 4) -> None:
    """Pretty-print a configuration dictionary or JSON string.

    Args:
        config: Configuration as a dict or JSON string.
        sort: Whether to sort keys alphabetically.
        indents: Number of spaces for indentation.
    """
    if isinstance(config, str):
        print(json.dumps(json.loads(config), sort_keys=sort, indent=indents))
    elif isinstance(config, dict):
        print(json.dumps(config, sort_keys=sort, indent=indents))
    else:
        raise ValueError(f"ERROR: Unsupported config type {type(config)}")
