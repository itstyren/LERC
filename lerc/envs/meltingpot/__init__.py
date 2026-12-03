from gymnasium.envs.registration import register

register(
    id="lercMeltingpot-v0",
    entry_point="lerc.envs.meltingpot.mp_repu:raw_env",
)
