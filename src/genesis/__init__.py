"""Project Genesis — persistent developmental individual (research prototype)."""

from .being import Genesis, MAX_SESSION, MAX_UNITS, SEED, STATE_VERSION
from .environments import LAWS, WORLD
from .runtime import serve

__all__ = [
    "Genesis",
    "MAX_SESSION",
    "MAX_UNITS",
    "SEED",
    "STATE_VERSION",
    "WORLD",
    "LAWS",
    "serve",
]
