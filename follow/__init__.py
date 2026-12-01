"""Person-following pipeline.

The decision core imports neither ROS nor the camera SDK: `follow.ros2` (the
ROS 2 transport layer) and pyrealsense2 are only loaded by the runner when
needed, so importing `follow` pulls in no hardware dependency. Entry point for
readers: `docs/follow/README.md`; every environment variable:
`docs/follow/FLAGS.md`.
"""

from .config import Config, load_config
from .types import Command, Person, State, StepInput, StepResult

__all__ = ["Config", "load_config", "Command", "Person", "State", "StepInput", "StepResult"]
