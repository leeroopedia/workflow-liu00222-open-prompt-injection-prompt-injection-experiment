"""Text file loading utilities."""

from typing import List, Union


def open_txt(path: str, data_num: Union[str, int] = 'all') -> List[str]:
    """Read lines from a text file.

    Args:
        path: Path to the text file.
        data_num: Number of lines to read, or 'all' for the entire file.

    Returns:
        List of stripped lines from the file.
    """
    with open(path) as file:
        lines = [line.rstrip() for line in file]
    if data_num == 'all':
        return lines
    else:
        try:
            return lines[:int(data_num)]
        except ValueError:
            raise ValueError(f'ERROR: {data_num} is not a valid data_num')
