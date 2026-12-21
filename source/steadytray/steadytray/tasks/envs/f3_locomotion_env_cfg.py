"""Velocity tracking on flat ground with the bare 28-DOF F3."""

import isaaclab.sim as sim_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from steadytray.assets.robots.f3 import F3_ACTION_SCALE, F3_CFG, F3_JOINT_ORDER
from steadytray.tasks import mdp

from .locomotion_env_cfg import FLAT_TERRAINS_CFG, RobotEnvCfg

# Pin the policy layout to the F3 PhysX order recorded at import. The reference
# order used for export (F3_JOINT_ORDER) instead groups all left leg joints first.
F3_POLICY_JOINTS = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
)
if sorted(F3_POLICY_JOINTS) != sorted(F3_JOINT_ORDER):
    raise ValueError("F3 policy joints must cover each F3 actuator exactly once.")


@configclass
class F3LocomotionEnvCfg(RobotEnvCfg):
    """Keep the common 50 Hz control, five-frame observations and velocity curriculum."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = F3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # Generate a local mesh for the height scanner without remote material or sky assets.
        self.scene.terrain.terrain_generator = FLAT_TERRAINS_CFG.replace(num_cols=20, curriculum=False)
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.4))
        self.scene.sky_light.spawn.texture_file = None
        self.curriculum.terrain_levels = None
        self.commands.base_velocity.class_type = mdp.UniformVelocityBodyCommand
        self.commands.base_velocity.debug_vis = False

        action = self.actions.JointPositionAction
        action.joint_names = list(F3_POLICY_JOINTS)
        action.preserve_order = True
        action.scale = F3_ACTION_SCALE.copy()
        for group in (self.observations.policy, self.observations.critic):
            for term in (group.joint_pos_rel, group.joint_vel_rel):
                term.params["asset_cfg"] = SceneEntityCfg(
                    "robot", joint_names=list(F3_POLICY_JOINTS), preserve_order=True
                )

        self.events.tray_holder_friction = None
        self.events.random_tray_holder_mass = None
        self.events.physics_material.params["asset_cfg"] = SceneEntityCfg("robot")
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names="(?!.*_ankle_roll_link$).*"
        )
        # The settled pelvis is about 0.858 m high. The torso origin is 0.0925 m above it.
        self.rewards.torso_height.params["target_height"] = 0.95
        # The ankle-roll link origin is 53 mm above the sole at rest.
        self.rewards.feet_clearance.params["target_height"] = 0.12
        self.terminations.base_height.params["minimum_height"] = 0.45


@configclass
class F3LocomotionPlayEnvCfg(F3LocomotionEnvCfg):
    """Replay with the full command range, no observation noise and no external pushes."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 8
        # Follow the first robot even when its terrain tile is far from the world origin.
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.eye = (3.0, 2.0, 1.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges.copy()
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
