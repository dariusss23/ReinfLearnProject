"""Evaluarea agentului "analyse", la fel ca evaluarea celorlalti agenti (rl/evaluate_agent_v2.py):
episoade de 500 de pasi, episodul k foloseste seed-ul seed + k, scorul = suma recompenselor medii.

Rulare (din folderul ReinfLearnProject):
    python -m rl.evaluate_analyse --model checkpoints/analyse/best.pt --seed 10000
    python -m rl.evaluate_analyse --model checkpoints/analyse_local/best.pt --seed 10000 --shield
        (--shield: fara Restore pe calculatoare fara niciun semn, vezi HostTracker.shield)
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from statistics import mean, stdev

import numpy as np
import torch

from rl.agent import build_message
from rl.agent_analyse import AnalysePPOAgent, build_analyse_state
from rl.analyse_obs import HostTracker
from rl.train_agent import is_agent_free, make_env


def play_eval_episode(task):
    model_path, seed, steps, shield = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    agent, _ = AnalysePPOAgent.load(model_path)
    env = make_env(seed, steps)
    observations, info = env.reset(seed=seed)
    names = sorted(env.possible_agents)
    trackers = {name: HostTracker(env, name, i) for i, name in enumerate(names)}

    score = 0.0
    for _ in range(steps):
        actions = {}
        for i, name in enumerate(names):
            trackers[name].observe(env, observations[name])
            if not is_agent_free(env, name):
                continue
            state = build_analyse_state(observations[name], i, trackers[name])
            mask = np.array(info[name]["action_mask"], dtype=bool)
            if shield:
                mask = trackers[name].shield(mask)
            action, _, _ = agent.act(state, mask)
            trackers[name].record_action(action)
            actions[name] = action

        messages = {name: build_message(observations[name], i) for i, name in enumerate(names)}
        observations, rewards, terminated, truncated, info = env.step(actions, messages=messages)
        score += float(np.mean(list(rewards.values())))
        if all(terminated.values()) or all(truncated.values()):
            break
    return score


def main():
    parser = argparse.ArgumentParser("Evaluare agent analyse")
    parser.add_argument("--model", default="checkpoints/analyse/best.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", default="results")
    parser.add_argument("--shield", action="store_true", help="fara Restore pe calculatoare fara niciun semn")
    args = parser.parse_args()

    tasks = [(args.model, args.seed + k, args.steps, args.shield) for k in range(args.episodes)]
    print(f"Evaluez analyse ({args.model}{', shield' if args.shield else ''}): {args.episodes} episoade x {args.steps} pasi, "
          f"{args.workers} workeri. Prima linie apare dupa cateva minute.", flush=True)

    scores, start = [], time.time()
    with mp.Pool(args.workers) as pool:
        for score in pool.imap(play_eval_episode, tasks):
            scores.append(score)
            done, elapsed = len(scores), time.time() - start
            print(f"[{done:3d}/{args.episodes}]  scor {score:8.1f}   medie {mean(scores):8.1f}   "
                  f"timp {elapsed / 60:5.1f} min   ramas~{elapsed / done * (args.episodes - done) / 60:5.1f} min",
                  flush=True)

    result = {"agent": "analyse" + ("_shield" if args.shield else ""), "model": args.model, "episodes": args.episodes, "steps": args.steps,
              "seed": args.seed, "mean": mean(scores), "stdev": stdev(scores) if len(scores) > 1 else 0.0,
              "min": min(scores), "max": max(scores), "seconds": round(time.time() - start, 1),
              "scores": scores}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"analyse{'_shield' if args.shield else ''}_{args.episodes}ep_{args.steps}steps.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"analyse: medie {result['mean']:.1f} +- {result['stdev']:.1f} "
          f"(min {result['min']:.1f}, max {result['max']:.1f}) -> {path}")


if __name__ == "__main__":
    main()
