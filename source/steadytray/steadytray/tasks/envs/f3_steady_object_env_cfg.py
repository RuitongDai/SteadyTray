"""Stage 3: F3 single-object transport with a privileged history encoder."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from .f3_locomotion_env_cfg import F3_POLICY_JOINTS
from .f3_steady_tray_env_cfg import F3SteadyTrayEnvCfg
from .steady_object_env_cfg import (
    ObjectCommandCfg,
    ObjectCurriculumCfg,
    ObjectEventCfg,
    ObjectObservationsCfg,
    ObjectRewardsCfg,
    ObjectSceneCfg,
    ObjectTerminationsCfg,
    ObjectTerminationsPlayCfg,
)


@configclass
class F3SteadyObjectEnvCfg(F3SteadyTrayEnvCfg):
    """Keep F3's tray reset and actor interface while adding the randomized cylinder."""

    # The prestartup event scales the cylinder independently in each environment.
    scene: ObjectSceneCfg = ObjectSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=False)
    events: ObjectEventCfg = ObjectEventCfg()
    observations: ObjectObservationsCfg = ObjectObservationsCfg()
    rewards: ObjectRewardsCfg = ObjectRewardsCfg()
    terminations: ObjectTerminationsCfg = ObjectTerminationsCfg()
    commands: ObjectCommandCfg = ObjectCommandCfg()
    curriculum: ObjectCurriculumCfg = ObjectCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # The parent already orders the policy, critic and action joints.
        encoder = self.observations.encoder
        for term in (encoder.joint_pos_rel, encoder.joint_vel_rel):
            term.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=list(F3_POLICY_JOINTS), preserve_order=True
            )


@configclass
class F3SteadyObjectPlayEnvCfg(F3SteadyObjectEnvCfg):
    """Replay the teacher with the same full command ranges as training."""

    terminations: ObjectTerminationsPlayCfg = ObjectTerminationsPlayCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 12
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 5
