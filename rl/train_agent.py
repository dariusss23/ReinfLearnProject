"""Antrenarea agentului PPO pe CybORG (CAGE Challenge 4).

Rulare (din folderul ReinfLearnProject):
    python -m rl.train_agent --config rl/configs/smoke_test.yaml

Pe scurt:
    1. joc un episod si notez ce a facut fiecare agent si ce recompensa a primit
    2. dupa cateva episoade, invat din ce am notat (agent.update)
    3. repet, si salvez modelul cel mai bun
"""

import argparse
import multiprocessing as mp
import os

import numpy as np
import torch
import yaml

from CybORG import CybORG
from CybORG.Agents import SleepAgent, EnterpriseGreenAgent, FiniteStateRedAgent
from CybORG.Agents.Wrappers import BlueEnterpriseWrapper
from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator

from rl.agent import PPOAgent, build_message, build_state, verify_action_layout
from rl.reward_wrappers import RewardShaper


DEFAULT_CONFIG = {
    "name": "final",             # numele experimentului (folderul din checkpoints/)
    "seed": 0,
    "total_episodes": 200,       # cate episoade jucam in total
    "episodes_per_update": 6,    # dupa cate episoade invatam
    "num_workers": 6,            # cate episoade ruleaza in paralel (1 = fara paralelizare)
    "episode_length": 500,       # cati pasi are un episod (500 ca la evaluarea oficiala)
    "reward_scale": 0.1,         # inmultim recompensa cu asta (ajuta PPO sa fie stabil)
    "shaping": "none",           # reward shaping: "none", "potential" sau "local" (rl/reward_wrappers.py)
    "shaping_coef": 1.0,         # cat de mult conteaza shaping-ul
    "agent": {},                 # setari pentru PPOAgent (lr, gamma, ...)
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


def play_episode(env, agent, config, seed=None):
    """Joaca un episod. Intoarce:
       - memory: pentru fiecare agent, lista deciziilor lui
       - scorul oficial al episodului (fara modificari, ca la evaluare)
    """
    observations, info = env.reset(seed=seed)
    agent_names = sorted(env.possible_agents)
    shaper = RewardShaper(config)
    shaper.reset(env)

    memory = {}
    for name in agent_names:
        memory[name] = {"states": [], "masks": [], "actions": [], "logps": [],
                        "values": [], "rewards": [], "dones": [], "durations": []}

    official_score = 0.0

    for _ in range(config["episode_length"]):

        actions = {}
        for i, name in enumerate(agent_names):
            if not is_agent_free(env, name):
                continue

            state = build_state(observations[name], i)              # observatie + cine sunt eu
            mask = np.array(info[name]["action_mask"], dtype=bool)  # ce actiuni sunt valide
            action, logp, value = agent.act(state, mask)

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

        # recompensa de antrenare (oficiala scalata + shaping), vezi rl/reward_wrappers.py
        # In timpul unei actiuni lungi, recompensa de la al k-lea pas valoreaza gamma ** k
        # (discount pe PASI, nu pe decizii; vezi compute_gae in rl/agent.py).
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
    """Ruleaza o singura data, la pornirea fiecarui worker."""
    torch.set_num_threads(1)     # fiecare worker foloseste un singur nucleu
    worker["config"] = config
    worker["env"] = make_env(config["seed"], config["episode_length"])
    worker["env"].reset(seed=config["seed"])
    verify_action_layout(worker["env"])   # harta actiunilor din agent.py == ordinea din mediu
    worker["agent"] = PPOAgent(**config["agent"])


def play_episode_in_worker(task):
    """Primeste greutatile curente ale retelei + un seed, joaca un episod."""
    weights, episode_seed = task
    agent = worker["agent"]
    agent.policy.load_state_dict(weights["policy"])
    agent.value_fn.load_state_dict(weights["value_fn"])
    torch.manual_seed(episode_seed)
    return play_episode(worker["env"], agent, worker["config"], seed=episode_seed)


def build_batch(agent, memories):
    states, masks, actions, logps, advantages, returns = [], [], [], [], [], []

    for m in memories:                      
        if not m["actions"]:
            continue
        adv, ret = agent.compute_gae(m["rewards"], m["values"], 0.0, m["dones"], m["durations"])
        states += m["states"]
        masks += m["masks"]
        actions += m["actions"]
        logps += m["logps"]
        advantages.append(adv)
        returns.append(ret)

    return {
        "obs":        torch.tensor(np.array(states), dtype=torch.float32),
        "masks":      torch.tensor(np.array(masks), dtype=torch.bool),
        "actions":    torch.tensor(actions, dtype=torch.long),
        "logp_old":   torch.tensor(logps, dtype=torch.float32),
        "advantages": torch.cat(advantages),
        "returns":    torch.cat(returns),
    }


# Antrenarea
def train(config):
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    folder = os.path.join("checkpoints", config["name"])
    os.makedirs(folder, exist_ok=True)

    agent = PPOAgent(**config["agent"])

    # Pornim workerii o singura data. Cu num_workers = 1 totul ruleaza in acest proces.
    if config["num_workers"] > 1:
        pool = mp.Pool(config["num_workers"], initializer=init_worker, initargs=(config,))
    else:
        pool = None
        init_worker(config)

    scores = []
    best_score = -float("inf")

    while len(scores) < config["total_episodes"]:

        # Fiecare episod primeste greutatile curente si un seed propriu.
        weights = {"policy": agent.policy.state_dict(), "value_fn": agent.value_fn.state_dict()}
        tasks = [(weights, config["seed"] * 100_000 + len(scores) + k)
                 for k in range(config["episodes_per_update"])]

        if pool:
            results = pool.map(play_episode_in_worker, tasks)     # episoadele ruleaza in paralel
        else:
            results = [play_episode_in_worker(t) for t in tasks]  # unul dupa altul

        memories = []
        for memory, score in results:
            memories += list(memory.values())
            scores.append(score)
            print(f"episode {len(scores):4d}   score {score:8.1f}")

        stats = agent.update(build_batch(agent, memories))
        print(f"   update: policy_loss={stats['policy_loss']:.3f}  "
              f"value_loss={stats['value_loss']:.3f}")

        avg_score = float(np.mean(scores[-20:]))
        agent.save(os.path.join(folder, "latest.pt"))
        if avg_score > best_score:
            best_score = avg_score
            agent.save(os.path.join(folder, "best.pt"))

    if pool:
        pool.close()
        pool.join()

    np.savetxt(os.path.join(folder, "scores.csv"), scores, delimiter=",")
    print(f"Gata! Cea mai buna medie: {best_score:.1f}. Modelele sunt in {folder}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="fisier YAML din rl/configs/")
    args = parser.parse_args()
    train(load_config(args.config))
