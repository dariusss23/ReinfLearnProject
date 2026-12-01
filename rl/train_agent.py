"""Antrenarea agentului PPO pe CybORG (CAGE Challenge 4).

Rulare (din folderul ReinfLearnProject):
    python -m rl.train_agent --config rl/configs/smoke_test.yaml

Pe scurt:
    1. joc un episod si notez ce a facut fiecare agent si ce recompensa a primit
    2. dupa cateva episoade, invat din ce am notat (agent.update)
    3. repet, si salvez modelul cel mai bun
"""

import argparse
import os

import numpy as np
import torch
import yaml

from CybORG import CybORG
from CybORG.Agents import SleepAgent, EnterpriseGreenAgent, FiniteStateRedAgent
from CybORG.Agents.Wrappers import BlueEnterpriseWrapper
from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator

from rl.agent import PPOAgent, build_state


DEFAULT_CONFIG = {
    "name": "baseline",          # numele experimentului (folderul din checkpoints/)
    "seed": 0,
    "total_episodes": 200,       # cate episoade jucam in total
    "episodes_per_update": 2,    # dupa cate episoade invatam
    "episode_length": 500,       # cati pasi are un episod (500 ca la evaluarea oficiala)
    "reward_scale": 0.1,         # inmultim recompensa cu asta (ajuta PPO sa fie stabil)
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
    cyborg = CybORG(scenario_generator=scenario, environment="sim", seed=seed)
    return BlueEnterpriseWrapper(cyborg, pad_spaces=True)


def is_agent_free(env, agent_name):
    """O actiune poate dura mai multi pasi. Cat timp ruleaza, agentul e ocupat."""
    actions_in_progress = env.env.environment_controller.actions_in_progress
    return actions_in_progress.get(agent_name) is None


def shape_reward(reward, config):
    """AICI se pune reward shaping-ul. Momentan doar scalam."""
    return reward * config["reward_scale"]


def play_episode(env, agent, config):
    """Joaca un episod. Intoarce:
       - memory: pentru fiecare agent, lista deciziilor lui
       - scorul oficial al episodului (fara modificari, ca la evaluare)
    """
    observations, info = env.reset()
    agent_names = sorted(env.possible_agents)       

    memory = {}
    for name in agent_names:
        memory[name] = {"states": [], "masks": [], "actions": [], "logps": [],
                        "values": [], "rewards": [], "dones": []}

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

            actions[name] = action

        observations, rewards, terminated, truncated, info = env.step(actions)

        official_score += np.mean(list(rewards.values()))

        for name in agent_names:
            if memory[name]["actions"]:
                memory[name]["rewards"][-1] += shape_reward(rewards[name], config)

        if all(terminated.values()) or all(truncated.values()):
            break

    for name in agent_names:
        if memory[name]["actions"]:
            memory[name]["dones"].append(1.0)

    return memory, official_score


def build_batch(agent, memories):
    states, masks, actions, logps, advantages, returns = [], [], [], [], [], []

    for m in memories:                      
        if not m["actions"]:
            continue
        adv, ret = agent.compute_gae(m["rewards"], m["values"], 0.0, m["dones"])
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

    env = make_env(config["seed"], config["episode_length"])
    agent = PPOAgent(**config["agent"])

    scores = []
    best_score = -float("inf")

    while len(scores) < config["total_episodes"]:

        memories = []
        for _ in range(config["episodes_per_update"]):
            memory, score = play_episode(env, agent, config)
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

    np.savetxt(os.path.join(folder, "scores.csv"), scores, delimiter=",")
    print(f"Gata! Cea mai buna medie: {best_score:.1f}. Modelele sunt in {folder}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="fisier YAML din rl/configs/")
    args = parser.parse_args()
    train(load_config(args.config))
