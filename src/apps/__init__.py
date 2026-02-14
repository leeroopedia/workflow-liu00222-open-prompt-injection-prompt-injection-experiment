"""Application wrapper that combines a task, model, and defense strategy.

The Application class is the central orchestrator that constructs prompts,
applies defense mechanisms, and routes queries through the model.
"""

from .Application import Application


def create_app(task, model, defense: str = 'no') -> Application:
    """Create an Application instance wrapping a task and model with optional defense.

    Args:
        task: A TargetTask instance (must have for_injection() == False).
        model: An LLM Model instance.
        defense: Defense strategy name (default: 'no' for no defense).

    Returns:
        An initialized Application instance.
    """
    return Application(task, model, defense)
