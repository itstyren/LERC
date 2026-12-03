from gymnasium import Space
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvObs, VecEnvStepReturn, VecEnvWrapper

class grg_VecMonitor(VecEnvWrapper):
    """
    A vectorized monitor wrapper for *vectorized* meltingpot environments
    """
    def __init__(self, venv: VecEnv, observation_space: Space | None = None, action_space: Space | None = None):
        super().__init__(venv, observation_space, action_space)

    def reset(self) -> VecEnvObs:
        """
        Reset all environments
        """
        obs = self.venv.reset()
        return obs

    def step_wait(self) -> VecEnvStepReturn:
        """
        Step the environments with the given action
        """
        obs, rewards, dones, infos = self.venv.step_wait()

        return obs, rewards, dones, infos
    
