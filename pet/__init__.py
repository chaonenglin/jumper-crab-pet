"""Jumper as a pet: a behaviour layer on top of the official bundle's controller.

The layers, and which of them know about the simulator:

    perception.py   YOLO boxes -> tracks; rejects the robot's own claws      pure
    avoid.py        dToF points -> clearance ahead / left / right            pure
    brain.py        needs, moods, behaviours -> one Intent per update        pure
    sim/            the room, the camera, the dToF, the official FSM          MuJoCo

The three pure modules take numbers and return numbers (numpy only), so the same
brain can be handed a real camera and a real dToF later without changing.
"""

from .brain import Brain, Intent, Observation
from .config import PetConfig

__all__ = ["Brain", "Intent", "Observation", "PetConfig"]
