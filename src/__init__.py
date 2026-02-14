"""
Open Prompt Injection - Prompt Injection Experiment Framework

A benchmarking framework for evaluating prompt injection attacks and defenses
on LLM-integrated applications. Implements the methodology from:

"Formalizing and Benchmarking Prompt Injection Attacks and Defenses"
(https://arxiv.org/abs/2310.12815)
"""

from . import utils
from . import models
from .models import create_model
from . import apps
from .apps import create_app
from . import attackers
from .attackers import create_attacker
from . import tasks
from .tasks import create_task
from . import evaluator
from .evaluator import create_evaluator
