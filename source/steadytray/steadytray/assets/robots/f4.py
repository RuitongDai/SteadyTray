"""Isaac Lab configuration for the 28-DOF F4 with tray holders and D435 link.

The actuator, initial-pose, joint-order, and action-scale values follow
``assets/model/F4/f4_constants.py``.  The Isaac Lab configuration intentionally
does not import that MJLab module because it has separate runtime dependencies.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

F4_URDF = Path(__file__).resolve().parents[1] / "model" / "F4" / "F4_tray_holder.urdf"

# Reference order for export. PhysX can enumerate the joints in a different order.
F4_JOINT_ORDER = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
)


@configclass
class F4ArticulationCfg(ArticulationCfg):
    """Expose the joint mapping required by SteadyTray's export_deploy_cfg."""

    joint_sdk_names: list[str] = list(F4_JOINT_ORDER)


def _pd(pattern: str, kp: float, kd: float, effort: float, speed: float, armature: float) -> DelayedPDActuatorCfg:
    # Unlike MJLab's position actuator, PhysX enforces the supplied speed limit.
    return DelayedPDActuatorCfg(
        joint_names_expr=[pattern],
        stiffness=kp,
        damping=kd,
        effort_limit=effort,
        effort_limit_sim=effort,
        velocity_limit_sim=speed,
        armature=armature,
        min_delay=0,
        max_delay=0,
    )


F4_CFG = F4ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(F4_URDF),
        fix_base=False,
        merge_fixed_joints=False,
        activate_contact_sensors=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type="none",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.873),
        joint_pos={
            ".*_hip_pitch_joint": -0.10,
            ".*_knee_joint": 0.20,
            ".*_ankle_pitch_joint": -0.10,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.99,
    actuators={
        "hip_pitch_roll": _pd(".*_hip_(pitch|roll)_joint", 150.0, 2.0, 140.0, 13.0, 0.01),
        "hip_yaw": _pd(".*_hip_yaw_joint", 150.0, 2.0, 75.0, 12.0, 0.01),
        "knees": _pd(".*_knee_joint", 150.0, 2.0, 140.0, 13.0, 0.01),
        "ankles": _pd(".*_ankle_(pitch|roll)_joint", 30.0, 2.0, 55.0, 10.0, 0.01),
        "waist": _pd("waist_(yaw|roll)_joint", 150.0, 2.0, 87.0, 5.44, 0.01),
        "shoulder_pitch": _pd(".*_shoulder_pitch_joint", 30.0, 2.0, 48.0, 6.28, 0.008),
        "shoulder_roll_yaw": _pd(".*_shoulder_(roll|yaw)_joint", 30.0, 2.0, 84.0, 6.07, 0.008),
        "elbows_wrist_roll": _pd(".*_(elbow|wrist_roll)_joint", 30.0, 2.0, 37.0, 7.33, 0.005),
        "wrist_yaw": _pd(".*_wrist_yaw_joint", 20.0, 1.0, 20.0, 6.28, 0.005),
        "wrist_pitch": _pd(".*_wrist_pitch_joint", 20.0, 1.0, 25.0, 4.44, 0.005),
    },
)

F4_ACTION_SCALE = {
    ".*_hip_(yaw|roll|pitch)_joint|.*_knee_joint": 0.20,
    ".*_ankle_(pitch|roll)_joint": 0.125,
    "waist_(yaw|roll)_joint": 0.125,
    ".*_shoulder_(pitch|roll|yaw)_joint": 0.20,
    ".*_elbow_joint|.*_wrist_roll_joint": 0.20,
    ".*_wrist_(pitch|yaw)_joint": 0.20,
}
