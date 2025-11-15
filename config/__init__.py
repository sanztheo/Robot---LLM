"""
Configuration package for robotic grasping system.

Exports:
    ROBOT_XML: MuJoCo model XML string
    RobotKinematics: Robot kinematic parameters
    SimulationConfig: Simulation settings
    GraspingConfig: Grasping behavior parameters
    SensorNames: Sensor identifiers
    CameraNames: Camera identifiers
"""

from .robot_config import (
    ROBOT_XML,
    RobotKinematics,
    SimulationConfig,
    GraspingConfig,
    SensorNames,
    CameraNames
)

__all__ = [
    'ROBOT_XML',
    'RobotKinematics',
    'SimulationConfig',
    'GraspingConfig',
    'SensorNames',
    'CameraNames'
]
