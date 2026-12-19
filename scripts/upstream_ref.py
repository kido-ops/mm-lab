"""Run the original mbt_gym (NumPy) as a reference. Needs ./upstream (git clone of JJJerome/mbt_gym)."""
import sys, time, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream"))

from mbt_gym.gym.TradingEnvironment import TradingEnvironment  # noqa: E402
from mbt_gym.agents.BaselineAgents import CarteaJaimungalMmAgent, AvellanedaStoikovAgent  # noqa: E402
from mbt_gym.rewards.RewardFunctions import CjMmCriterion  # noqa: E402
from mbt_gym.gym.helpers.generate_trajectory import generate_trajectory  # noqa: E402


def make_env(n, seed, phi=0.01, alpha=0.001, q_max=20):
    return TradingEnvironment(
        num_trajectories=n,
        reward_function=CjMmCriterion(per_step_inventory_aversion=phi, terminal_inventory_aversion=alpha),
        max_inventory=q_max,
        seed=seed,
        normalise_action_space=False,
        normalise_observation_space=False,
    )


def episode_stats(agent_name="cj", n=20000, seed=1):
    env = make_env(n, seed)
    agent = CarteaJaimungalMmAgent(env=env) if agent_name == "cj" else AvellanedaStoikovAgent(risk_aversion=0.1, env=env)
    t = time.time()
    obs, actions, rewards = generate_trajectory(env, agent)
    secs = time.time() - t
    total = rewards[:, 0, :].sum(axis=1)
    inv_final = obs[:, 1, -1]
    return {"mean": float(total.mean()), "se": float(total.std() / np.sqrt(n)), "sd": float(total.std()),
            "inv_final_sd": float(inv_final.std()), "secs": secs, "steps": n * env.n_steps}


if __name__ == "__main__":
    import json
    print(json.dumps({a: episode_stats(a) for a in ["cj", "as"]}, indent=1))
