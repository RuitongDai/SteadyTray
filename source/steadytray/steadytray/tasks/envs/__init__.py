import gymnasium as gym

for task_id, runner in (
    ("F3-Pre-Locomotion", "F3PreLocomotionPPORunnerCfg"),
    ("F3-Locomotion", "F3LocomotionPPORunnerCfg"),
):
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.f3_locomotion_env_cfg:F3LocomotionEnvCfg",
            "play_env_cfg_entry_point": f"{__name__}.f3_locomotion_env_cfg:F3LocomotionPlayEnvCfg",
            "rsl_rl_cfg_entry_point": f"steadytray.tasks.agents.f3_rsl_rl_ppo_cfg:{runner}",
        },
    )

gym.register(
    id="F3-Steady-Tray",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.f3_steady_tray_env_cfg:F3SteadyTrayEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.f3_steady_tray_env_cfg:F3SteadyTrayPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "steadytray.tasks.agents.f3_rsl_rl_ppo_cfg:F3SteadyTrayPPORunnerCfg",
    },
)

gym.register(
    id="F3-Steady-Object",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.f3_steady_object_env_cfg:F3SteadyObjectEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.f3_steady_object_env_cfg:F3SteadyObjectPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "steadytray.tasks.agents.f3_rsl_rl_ppo_cfg:F3AdapterSteadyObjectRunnerCfg",
    },
)

gym.register(
    id="F3-Steady-Object-Distillation",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.f3_steady_object_distill_env_cfg:F3SteadyObjectDistillEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.f3_steady_object_distill_env_cfg:F3SteadyObjectDistillPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "steadytray.tasks.agents.f3_rsl_rl_ppo_cfg:F3AdapterDistillationRunnerCfg",
    },
)

gym.register(
    id="G1-Steady-Tray-Pre-Locomotion",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.locomotion_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.locomotion_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"steadytray.tasks.agents.rsl_rl_ppo_cfg:G1PPORunnerCfg",
    },
)

gym.register(
    id="G1-Steady-Tray-Locomotion",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.locomotion_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.locomotion_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"steadytray.tasks.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

gym.register(
    id="G1-Steady-Tray",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.steady_tray_env_cfg:SteadyTrayEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.steady_tray_env_cfg:SteadyTrayPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"steadytray.tasks.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

gym.register(
    id="G1-Steady-Object",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.steady_object_env_cfg:SteadyObjectEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.steady_object_env_cfg:SteadyObjectPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"steadytray.tasks.agents.rsl_rl_ppo_cfg:G1AdapterSteadyTrayRunnerCfg",
    },
)

gym.register(
    id="G1-Steady-Object-Distillation",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.steady_object_distill_env_cfg:SteadyObjectDistillEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.steady_object_distill_env_cfg:SteadyObjectDistillPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"steadytray.tasks.agents.rsl_rl_ppo_cfg:G1AdapterDistillationRunnerCfg",
    },
)
