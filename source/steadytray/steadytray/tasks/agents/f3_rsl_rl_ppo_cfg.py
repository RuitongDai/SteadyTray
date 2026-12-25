# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO runners for F3 locomotion and tray carrying."""

from isaaclab.utils import configclass

from steadytray.tasks.envs.f3_locomotion_env_cfg import F3_POLICY_JOINTS

from .rsl_rl_ppo_cfg import (
    BasePPORunnerCfg,
    G1AdapterDistillationRunnerCfg,
    G1AdapterSteadyTrayRunnerCfg,
    RslRlAdaptedActorCriticCfg,
    RslRlAdapterDistillationAlgorithmCfg,
    RslRlPpoAlgorithmCurriculumCfg,
)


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


@configclass
class F3AdapterSteadyObjectRunnerCfg(G1AdapterSteadyTrayRunnerCfg):
    """Use the shared Transformer and FiLM PPO settings with F3 stage 2 checkpoints."""

    experiment_name = "f3_locomotion"
    run_name = "object_teacher"
    save_interval = 500


@configclass
class F3AdapterDistillationRunnerCfg(G1AdapterDistillationRunnerCfg):
    """Distill the F3 privileged teacher into a camera-pose student with FiLM."""

    experiment_name = "f3_locomotion"
    run_name = "object_student"
    save_interval = 500
    max_iterations = 50000

    policy = RslRlAdaptedActorCriticCfg(
        class_name="AdaptedStudentTeacher",
        adapter_type="film",
        init_noise_std=1.0e-3,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        encoder_type="transformer",
        ctx_dim=64,
        encoder_layers=2,
        num_heads=4,
        encoder_dropout=0.0,
        use_gate=False,
        adapter_hidden=128,
        clamp_gamma=3.0,
        residual_hidden_dims=[512, 256, 128],
        clamp_residual=None,
    )

    algorithm = RslRlAdapterDistillationAlgorithmCfg(
        class_name="Distillation",
        num_learning_epochs=1,
        learning_rate=5.0e-5,
        gradient_length=1,
        max_grad_norm=0.5,
        embedding_loss_coef=1.0,
        action_loss_coef=1.0,
        loss_type="mse",
        use_dagger=False,
        dagger_beta_start=1.0,
        dagger_beta_end=0.0,
        dagger_decay_steps=500,
        dagger_schedule_type="linear",
    )
