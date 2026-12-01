# Repository guidance

Follow the [Lucid Conduct naming conventions](../robot_runtime/docs/naming-conventions.md) when introducing or reviewing names.

This repository owns the portable cone-driving policy. Keep the Python package importable without ROS, Isaac Sim, a GPU, hardware drivers or a simulator. Use only observations, calibration, timestamps and issued commands that a physical car could supply. The adapter supplies measurements in the frames and units documented in the README. Keep surveyed tracks and vehicle truth in external evaluation tools.

Follow the shared [repository setup and release guide](../robot_runtime/docs/repository-setup-and-releases.md) ([GitHub copy](https://github.com/pbeuchat43/robot_runtime/blob/dev/docs/repository-setup-and-releases.md)) for branching, integration and releases.

Keep tunable settings in the shipped TOML profile. Exercise changes through the installed package and the public session entry point. For numerical changes also run the recorded command and VIO replays in the sibling robot_sim repository. Keep camera identifiers and private raw captures out of committed fixtures.
