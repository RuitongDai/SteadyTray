"""Stage 2: carry a free, empty tray with the F3 locomotion policy."""

from isaaclab.utils import configclass

from .f3_locomotion_env_cfg import F3LocomotionEnvCfg
from .steady_tray_env_cfg import (
    TrayEventCfg,
    TrayRewardsCfg,
    TraySceneCfg,
    TrayTerminationsCfg,
    TrayTerminationsPlayCfg,
)

# Pelvis frame at the F3 reset pose. The tray's back edge clears the rear stops
# by 8.5 mm. Its center is 9 mm above the bottom, with a 1 mm gap to the supports.
TRAY_INITIAL_POS = (0.3345, 0.0, 0.2575 + 0.009 + 0.001)


@configclass
class F3SteadyTrayEnvCfg(F3LocomotionEnvCfg):
    """Reuse the tray task terms and preserve F3's joint order and observations."""

    scene: TraySceneCfg = TraySceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=True)
    events: TrayEventCfg = TrayEventCfg()
    rewards: TrayRewardsCfg = TrayRewardsCfg()
    terminations: TrayTerminationsCfg = TrayTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Both robots use a pelvis root and the same left/right holder link names.
        x, y, z = TRAY_INITIAL_POS
        self.events.reset_tray_pos.params["relative_pose"].update(x=x, y=y, z=z)


@configclass
class F3SteadyTrayPlayEnvCfg(F3SteadyTrayEnvCfg):
    """Replay at full command ranges and keep falls visible until timeout."""

    terminations: TrayTerminationsPlayCfg = TrayTerminationsPlayCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 12
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 5
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges.copy()
