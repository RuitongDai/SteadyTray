# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO runners for F3 locomotion and tray carrying."""

from isaaclab.utils import configclass

from steadytray.tasks.envs.f3_locomotion_env_cfg import F3_POLICY_JOINTS

from .rsl_rl_ppo_cfg import BasePPORunnerCfg, RslRlPpoAlgorithmCurriculumCfg


@configclass
class F3LocomotionPPORunnerCfg(BasePPORunnerCfg):
    """Use a shared checkpoint directory so --resume --load_run works across both stages."""
    save_interval = 500
    experiment_name = "f3_locomotion"
    run_name = "full_body"


@configclass
class F3PreLocomotionPPORunnerCfg(F3LocomotionPPORunnerCfg):
    """Penalize arm action means and exploration while keeping all 28 policy outputs."""

    run_name = "pre_locomotion"
    algorithm = RslRlPpoAlgorithmCurriculumCfg(
        **BasePPORunnerCfg().algorithm.to_dict(),
        upper_body_cur_cfg={
            "coeff": 1.0,
            "joint_indices": [
                i
                for i, name in enumerate(F3_POLICY_JOINTS)
                if any(part in name for part in ("shoulder", "elbow", "wrist"))
            ],
            "use_curriculum": False,
            "curriculum_threshold": 1.0,
        },
    )


@configclass
class F3SteadyTrayPPORunnerCfg(F3LocomotionPPORunnerCfg):
    """Resume locomotion in the same experiment directory without the arm regularizer."""

    run_name = "steady_tray"
