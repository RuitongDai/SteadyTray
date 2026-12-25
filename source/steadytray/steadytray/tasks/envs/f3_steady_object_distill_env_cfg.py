"""Stage 4: F3 camera-observation encoder distillation with FiLM."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from steadytray.tasks import mdp

from .f3_locomotion_env_cfg import F3_POLICY_JOINTS
from .f3_steady_object_env_cfg import F3SteadyObjectEnvCfg
from .steady_object_env_cfg import ObjectObservationsCfg, ObjectSceneCfg


@configclass
class F3DistillSceneCfg(ObjectSceneCfg):
    """F3 object scene with a torso-mounted D435 reference frame."""

    object_camera_transform: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/d435_link",
        update_period=1.0 / 30.0,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Object",
                name="object",
            ),
        ],
    )


@configclass
class F3DistillObservationsCfg(ObjectObservationsCfg):
    """Teacher uses privileged simulation state, student uses camera pose."""

    @configclass
    class StudentEncoderCfg(ObsGroup):
        """Proprioception and camera pose available to the deployable student."""

        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, scale=0.2,
            noise=Unoise(n_min=-0.2, n_max=0.2), clip=(-25.0, 25.0)
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05,
            noise=Unoise(n_min=-1.5, n_max=1.5), clip=(-100.0, 100.0)
        )
        last_action = ObsTerm(func=mdp.last_action)
        camera_object_obs = ObsTerm(
            func=mdp.CombinedCameraObjectObservations,
            params={
                "camera_sensor_cfg": SceneEntityCfg("object_camera_transform"),
                "object_asset_cfg": SceneEntityCfg("object"),
                "target_frame_name": "object",
                "scale_event_term_name": "random_object_scale",
                "include_pos": True,
                "include_quat": True,
                "pos_scale": 1.0,
                "quat_scale": 1.0,
                "pos_clip": (-1.0, 1.0),
                "quat_clip": None,
                "pos_noise": Unoise(n_min=-0.05, n_max=0.05),
                "quat_noise_std": 0.2,
            },
            delay_min_lag=0,
            delay_max_lag=3,
            delay_per_env=True,
            delay_hold_prob=0.2,
            delay_update_period=10,
            delay_per_env_phase=True,
        )

        def __post_init__(self):
            self.history_length = 32
            self.enable_corruption = True
            self.flatten_history_dim = False

    student_encoder: StudentEncoderCfg = StudentEncoderCfg()


@configclass
class F3SteadyObjectDistillEnvCfg(F3SteadyObjectEnvCfg):
    """F3 student-teacher distillation environment."""

    scene: F3DistillSceneCfg = F3DistillSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=False
    )
    observations: F3DistillObservationsCfg = F3DistillObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # The inherited encoder is the privileged teacher input. Both teacher
        # and student must use the same F3 actuator order for proprioception.
        for group in (self.observations.encoder, self.observations.student_encoder):
            for term in (group.joint_pos_rel, group.joint_vel_rel):
                term.params["asset_cfg"] = SceneEntityCfg(
                    "robot", joint_names=list(F3_POLICY_JOINTS), preserve_order=True
                )


@configclass
class F3SteadyObjectDistillPlayEnvCfg(F3SteadyObjectDistillEnvCfg):
    """Replay configuration for the F3 student encoder."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 12
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 5
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges.copy()
