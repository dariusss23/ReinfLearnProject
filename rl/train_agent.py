"""Antrenarea agentului PPO, dupa bucla din laborator (LunarLander-v3).

Rulare (din folderul ReinfLearnProject):
    python -m rl.train_agent --config rl/configs/analyse.yaml
    python -m rl.train_agent --config rl/configs/smoke_test.yaml      # test rapid

La fiecare epoca: jucam cateva episoade, calculam GAE, antrenam reteaua, salvam modelul.
"""

import argparse
import multiprocessing as mp
import os
import time

import matplotlib
matplotlib.use("Agg")                     # salvam graficul in fisier, fara fereastra
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from CybORG import CybORG
from CybORG.Agents import SleepAgent, EnterpriseGreenAgent, FiniteStateRedAgent
from CybORG.Agents.Wrappers import BlueEnterpriseWrapper
from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator

from rl.agent import PPOAgent
from rl.observations import HostTracker, build_message, build_state, verify_action_layout
from rl.reward_wrappers import RewardShaper


DEFAULT_CONFIG = {
    "name": "final",             # numele experimentului (folderul din checkpoints/)
    "seed": 0,
    "total_episodes": 200,       # cate episoade jucam in total
    "episodes_per_update": 6,    # cate episoade are o epoca (dupa cate episoade invatam)
    "num_workers": 6,            # cate episoade ruleaza in paralel (1 = fara paralelizare)
    "episode_length": 500,       # cati pasi are un episod (500 ca la evaluarea oficiala)
    "reward_scale": 0.1,         # inmultim recompensa cu asta (ajuta PPO sa fie stabil)
    "shaping": "none",           # reward shaping: "none", "potential" sau "local" (rl/reward_wrappers.py)
    "shaping_coef": 1.0,         # cat de mult conteaza shaping-ul
    "shield": False,             # True = fara Restore pe calculatoare fara niciun semn (HostTracker.shield)
    "init_model": None,          # pornim de la un model deja antrenat (doar greutatile)
    "agent": {},                 # setari pentru PPOAgent (lr, gamma, memory, ...)
}


def load_config(yaml_path):
    config = dict(DEFAULT_CONFIG)
    if yaml_path:
        with open(yaml_path, encoding="utf-8") as f:
            config.update(yaml.safe_load(f))
    return config


def make_env(seed, episode_length):
    """Reteaua simulata: noi suntem blue, green = utilizatori, red = atacatorul."""
    scenario = EnterpriseScenarioGenerator(
        blue_agent_class=SleepAgent,           # inlocuit de agentul nostru
        green_agent_class=EnterpriseGreenAgent,
        red_agent_class=FiniteStateRedAgent,
        steps=episode_length,
    )
    cyborg = CybORG(scenario_generator=scenario, seed=seed)
    return BlueEnterpriseWrapper(cyborg, pad_spaces=True)


def is_agent_free(env, agent_name):
    """O actiune poate dura mai multi pasi. Cat timp ruleaza, agentul e ocupat."""
    actions_in_progress = env.env.environment_controller.actions_in_progress
    return actions_in_progress.get(agent_name) is None


# ============================================================
# Un episod: fiecare paznic noteaza ce a vazut, ce a facut si ce a primit
# ============================================================
def play_episode(env, agent, config, seed=None):
    """Intoarce memoria deciziilor fiecarui paznic si scorul oficial al episodului."""
    observations, info = env.reset(seed=seed)
    agent_names = sorted(env.possible_agents)
    shaper = RewardShaper(config)
    shaper.reset(env)
    trackers = {name: HostTracker(env, name, i) for i, name in enumerate(agent_names)}

    memory = {}
    for name in agent_names:
        memory[name] = {"states": [], "masks": [], "actions": [], "logps": [],
                        "values": [], "rewards": [], "dones": [], "durations": []}

    official_score = 0.0

    for _ in range(config["episode_length"]):

        actions = {}
        for i, name in enumerate(agent_names):
            trackers[name].observe(env, observations[name])       # mereu, chiar daca e ocupat
            if not is_agent_free(env, name):
                continue

            state = build_state(observations[name], i, trackers[name] if agent.memory else None)
            mask = np.array(info[name]["action_mask"], dtype=bool)  # ce actiuni sunt valide
            if config.get("shield"):
                mask = trackers[name].shield(mask)
            action, logp, value = agent.act(state, mask)
            trackers[name].record_action(action)

            m = memory[name]
            if m["actions"]:
                m["dones"].append(0.0)
            m["states"].append(state)
            m["masks"].append(mask)
            m["actions"].append(action)
            m["logps"].append(logp)
            m["values"].append(value)
            m["rewards"].append(0.0)
            m["durations"].append(0)         # cati pasi a durat decizia (creste mai jos)

            actions[name] = action

        # fiecare paznic le spune celorlalti ce vede in zonele lui (ajunge la pasul urmator)
        messages = {name: build_message(observations[name], i) for i, name in enumerate(agent_names)}
        observations, rewards, terminated, truncated, info = env.step(actions, messages=messages)

        official_score += np.mean(list(rewards.values()))

        # recompensa de antrenare (oficiala scalata + shaping), vezi rl/reward_wrappers.py.
        # In timpul unei actiuni lungi, recompensa de la al k-lea pas valoreaza gamma ** k.
        shaped = shaper.shape(env, rewards)
        for name in agent_names:
            m = memory[name]
            if m["actions"]:
                m["rewards"][-1] += agent.gamma ** m["durations"][-1] * shaped[name]
                m["durations"][-1] += 1

        if all(terminated.values()) or all(truncated.values()):
            break

    for name in agent_names:
        if memory[name]["actions"]:
            memory[name]["dones"].append(1.0)

    return memory, official_score


# Fiecare proces paralel ("worker") are propriul mediu si propria copie a retelei.
worker = {}


def init_worker(config):
    torch.set_num_threads(1)
    worker["config"] = config
    worker["env"] = make_env(config["seed"], config["episode_length"])
    worker["env"].reset(seed=config["seed"])
    verify_action_layout(worker["env"])   # harta actiunilor din agent.py == ordinea din mediu
    worker["agent"] = PPOAgent(**config["agent"])


def play_one_episode(task):
    weights, episode_seed = task
    agent = worker["agent"]
    agent.policy.load_state_dict(weights["policy"])
    agent.value_fn.load_state_dict(weights["value_fn"])
    torch.manual_seed(episode_seed)
    return play_episode(worker["env"], agent, worker["config"], seed=episode_seed)


# ============================================================
# Main Training Loop
# ============================================================
def train(config):
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    folder = os.path.join("checkpoints", config["name"])
    os.makedirs(folder, exist_ok=True)

    agent = PPOAgent(**config["agent"])
    if config.get("init_model"):
        agent.load(config["init_model"])
        print(f"Pornesc de la modelul {config['init_model']}", flush=True)

    episodes_per_epoch = config["episodes_per_update"]
    epochs = int(np.ceil(config["total_episodes"] / episodes_per_epoch))
    total = epochs * episodes_per_epoch
    reward_history = []
    best = -float("inf")

    if config["num_workers"] > 1:
        pool = mp.Pool(config["num_workers"], initializer=init_worker, initargs=(config,))
    else:
        pool = None
        init_worker(config)

    print(f"{epochs} epoci x {episodes_per_epoch} episoade x {config['episode_length']} pasi, "
          f"{config['num_workers']} workeri. Primul episod apare dupa ~1-2 minute.", flush=True)
    start = time.time()

    for epoch in range(epochs):

        observations = []
        masks = []
        actions = []
        logps = []
        values = []
        rewards = []
        dones = []
        durations = []

        # Colectam episodes_per_epoch episoade (in paralel, fiecare cu seed-ul lui)
        weights = {"policy": agent.policy.state_dict(), "value_fn": agent.value_fn.state_dict()}
        tasks = [(weights, config["seed"] * 100_000 + len(reward_history) + k)
                 for k in range(episodes_per_epoch)]
        results = pool.imap_unordered(play_one_episode, tasks) if pool else map(play_one_episode, tasks)

        for memory, ep_reward in results:
            reward_history.append(ep_reward)
            done = len(reward_history)
            elapsed = time.time() - start
            print(f"   episod {done:4d}/{total}   reward {ep_reward:8.1f}   "
                  f"timp {elapsed / 60:5.1f} min   "
                  f"ramas~{elapsed / done * (total - done) / 60:5.1f} min", flush=True)

            # traiectoriile celor 5 paznici, puse una dupa alta;
            # dones = 1 la capatul fiecareia, deci GAE nu "curge" dintr-una in alta
            for m in memory.values():
                observations += m["states"]
                masks += m["masks"]
                actions += m["actions"]
                logps += m["logps"]
                values += m["values"]
                rewards += m["rewards"]
                dones += m["dones"]
                durations += m["durations"]

        # Convert to tensors
        obs_tensor = torch.tensor(np.array(observations), dtype=torch.float32)
        masks_tensor = torch.tensor(np.array(masks), dtype=torch.bool)
        actions_tensor = torch.tensor(actions)
        logp_tensor = torch.tensor(logps, dtype=torch.float32)
        next_value = 0.0                                   # ultimul pas e mereu sfarsit de episod

        advantages, returns = agent.compute_gae(rewards, values, next_value, dones, durations)

        # Train PPO
        policy_loss, value_loss = agent.train(obs_tensor, masks_tensor, actions_tensor,
                                              logp_tensor, advantages, returns)

        mean_reward = np.mean(reward_history[-20:])
        print(f"[Epoch {epoch}] Mean Reward = {mean_reward:.1f}   "
              f"(policy_loss {policy_loss:.3f}, value_loss {value_loss:.3f})", flush=True)

        agent.save(os.path.join(folder, "latest.pt"))
        if mean_reward > best:
            best = mean_reward
            agent.save(os.path.join(folder, "best.pt"))
        np.savetxt(os.path.join(folder, "scores.csv"), reward_history, delimiter=",")

    if pool:
        pool.close()
        pool.join()

    # ============================================================
    # Plot training curve
    # ============================================================
    plt.figure(figsize=(12, 6))
    plt.plot(reward_history, label="Episode Reward", alpha=0.5)

    if len(reward_history) > 20:
        rolling = np.convolve(reward_history, np.ones(20) / 20, mode="valid")
        plt.plot(rolling, label="Moving Average (20)", linewidth=3)

    plt.title("PPO on CybORG (CAGE Challenge 4)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(folder, "training_curve.png"))
    print(f"Gata! Cea mai buna medie: {best:.1f}. Modele + grafic in {folder}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="fisier YAML din rl/configs/")
    args = parser.parse_args()
    train(load_config(args.config))
