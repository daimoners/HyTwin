"""Continua un modello PPO di altri N step con le stesse impostazioni (4 ambienti, seed+i). Uso: model_in model_out seed steps."""
import sys
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from hytwin.simulation.scenario import Scenario
from hytwin.rl.network_trainer import make_env

def factory(topo, seed):
    def f():
        e = make_env(topo); e.reset(seed=seed); return Monitor(e)
    return f

if __name__ == "__main__":
    src, dst, seed, steps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
    env = SubprocVecEnv([factory(topo, 1000 * (seed + 1) + i) for i in range(4)], start_method="fork")
    model = PPO.load(src, env=env, device="cpu")
    model.learn(total_timesteps=steps, reset_num_timesteps=False)
    model.save(dst)
