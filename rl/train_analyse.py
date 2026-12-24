"""Antrenarea agentului "analyse" (rl/agent_analyse.py + rl/analyse_obs.py).

Rulare (din folderul ReinfLearnProject):
    python -m rl.train_analyse --config rl/configs/analyse.yaml

Aceeasi bucla ca rl/train_agent.py; diferente:
    - fiecare paznic are un HostTracker care tine minte alertele si rezultatul lui Analyse;
    - afiseaza progresul si salveaza scores.csv dupa fiecare update.
"""

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from rl.agent import build_message, verify_action_layout
from rl.agent_analyse import AnalysePPOAgent, build_analyse_state
from rl.analyse_obs import HostTracker
from rl.reward_wrappers import RewardShaper
from rl.train_agent import build_batch, is_agent_free, load_config, make_env


def play_episode(env, agent, config, seed=None):
    """Joaca un episod. Intoarce memoria deciziilor fiecarui agent si scorul oficial."""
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
            trackers[name].observe(env, observations[name])     # mereu, chiar daca e ocupat
            if not is_agent_free(env, name):
                continue

            state = build_analyse_state(observations[name], i, trackers[name])
            mask = np.array(info[name]["action_mask"], dtype=bool)
            if config.get("shield"):                              # vezi HostTracker.shield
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
            m["durations"].append(0)

            actions[name] = action

        messages = {name: build_message(observations[name], i) for i, name in enumerate(agent_names)}
        observations, rewards, terminated, truncated, info = env.step(actions, messages=messages)

        official_score += np.mean(list(rewards.values()))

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


worker = {}


def init_worker(config):
    torch.set_num_threads(1)
    worker["config"] = config
    worker["env"] = make_env(config["seed"], config["episode_length"])
    worker["env"].reset(seed=config["seed"])
    verify_action_layout(worker["env"])
    worker["agent"] = AnalysePPOAgent(**config["agent"])


def play_episode_in_worker(task):
    weights, episode_seed = task
    agent = worker["agent"]
    agent.policy.load_state_dict(weights["policy"])
    agent.value_fn.load_state_dict(weights["value_fn"])
    torch.manual_seed(episode_seed)
    return play_episode(worker["env"], agent, worker["config"], seed=episode_seed)


def train(config):
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    folder = os.path.join("checkpoints", config["name"])
    os.makedirs(folder, exist_ok=True)

    agent = AnalysePPOAgent(**config["agent"])

    # Optional: continuam de la un model deja antrenat (cheia "init_model" din config),
    # in loc sa pornim de la zero. Optimizatorii pornesc din nou, cu lr-ul din config.
    if config.get("init_model"):
        trained, _ = AnalysePPOAgent.load(config["init_model"])
        agent.policy.load_state_dict(trained.policy.state_dict())
        agent.value_fn.load_state_dict(trained.value_fn.state_dict())
        print(f"Pornesc de la modelul {config['init_model']}", flush=True)

    if config["num_workers"] > 1:
        pool = mp.Pool(config["num_workers"], initializer=init_worker, initargs=(config,))
    else:
        pool = None
        init_worker(config)

    scores = []
    best_score = -float("inf")
    total = config["total_episodes"]
    start = time.time()
    print(f"Pornesc antrenarea analyse: {total} episoade x {config['episode_length']} pasi, "
          f"{config['episodes_per_update']} episoade/update, {config['num_workers']} workeri", flush=True)
    print("Primul episod apare dupa ~1-2 minute (cat dureaza un episod de 500 de pasi).", flush=True)

    while len(scores) < total:

        weights = {"policy": agent.policy.state_dict(), "value_fn": agent.value_fn.state_dict()}
        tasks = [(weights, config["seed"] * 100_000 + len(scores) + k)
                 for k in range(config["episodes_per_update"])]

        # fiecare episod e afisat imediat ce se termina (nu asteptam tot grupul)
        if pool:
            results = pool.imap_unordered(play_episode_in_worker, tasks)
        else:
            results = (play_episode_in_worker(t) for t in tasks)

        memories = []
        for memory, score in results:
            memories += list(memory.values())
            scores.append(score)
            done = len(scores)
            elapsed = time.time() - start
            print(f"episode {done:4d}/{total}   score {score:8.1f}   "
                  f"timp {elapsed / 60:5.1f} min   ramas~{elapsed / done * (total - done) / 60:6.1f} min",
                  flush=True)

        stats = agent.update(build_batch(agent, memories))
        print(f"   update: policy_loss={stats['policy_loss']:.3f}  "
              f"value_loss={stats['value_loss']:.3f}")

        avg_score = float(np.mean(scores[-20:]))
        agent.save(os.path.join(folder, "latest.pt"))
        if avg_score > best_score:
            best_score = avg_score
            agent.save(os.path.join(folder, "best.pt"))
        np.savetxt(os.path.join(folder, "scores.csv"), scores, delimiter=",")

        done = len(scores)
        elapsed = time.time() - start
        print(f"[{done}/{total}  {100 * done / total:5.1f}%]  "
              f"medie(ultimele 20)={avg_score:8.1f}  best={best_score:8.1f}  "
              f"timp={elapsed / 60:5.1f} min  ramas~{elapsed / done * max(total - done, 0) / 60:5.1f} min",
              flush=True)

    if pool:
        pool.close()
        pool.join()

    print(f"Gata! Cea mai buna medie: {best_score:.1f}. Modelele sunt in {folder}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="fisier YAML din rl/configs/")
    args = parser.parse_args()
    train(load_config(args.config))
