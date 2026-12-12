"""Evaluare si baseline-uri.

Rulare (din folderul ReinfLearnProject):
    python -m rl.evaluate_agent --agent sleep
    python -m rl.evaluate_agent --agent random
    python -m rl.evaluate_agent --agent sleep --episodes 5 --steps 50   # test rapid

Ce este un baseline?
    Un agent foarte simplu, fara invatare, cu care comparam agentul PPO.
    Daca PPO nu bate nici agentul care nu face nimic, nu a invatat nimic util.

    - sleep:  toti paznicii stau degeaba (actiunea Sleep) la fiecare pas.
              Arata cat de rau e scorul daca red ataca nestingherit.
    - random: fiecare paznic alege o actiune valida la intamplare.
              Arata ce scor iese din "actiuni fara cap"; de obicei e mai rau
              decat sleep, pentru ca blocheaza trafic si deranjeaza utilizatorii.
    - react: daca vede un proces suspect pe un pc, il restaureaza (actiunea Restore). Altfel, alege actiunea Sleep.

Evaluarea seamana cu cea oficiala (CybORG/Evaluation/evaluation.py):
    episoade de 500 de pasi, la fiecare pas media recompenselor celor 5 paznici,
    scorul episodului = suma pe toti pasii. Rezultatul: media si abaterea standard.
Fiecare episod k foloseste seed-ul seed + k, deci toti agentii sunt testati
pe exact aceleasi episoade si se pot compara corect.
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from statistics import mean, stdev

import numpy as np

from rl.train_agent import is_agent_free, make_env


# ---------------------------------------------------------------------------
# Baseline-uri. Fiecare primeste masca de actiuni valide a unui paznic si
# intoarce numarul actiunii (0..241), ca si agentul PPO.
# ---------------------------------------------------------------------------

class SleepBaseline:
    """Alege mereu actiunea Sleep (nu face nimic)."""

    def __init__(self, env):
        # pozitia lui Sleep in lista de actiuni a fiecarui paznic
        self.sleep_index = {name: env.action_labels(name).index("Sleep")
                            for name in env.possible_agents}

    def choose(self, name, obs, mask, rng):
        return self.sleep_index[name]


class RandomBaseline:
    """Alege la intamplare (uniform) una dintre actiunile valide."""

    def __init__(self, env):
        pass

    def choose(self, name, obs, mask, rng):
        valid = np.flatnonzero(mask)
        return int(rng.choice(valid))

class ReactBaseline:
    """Daca vede proces suspect pe un pc, il restaureaza. Altfel Sleep."""

    def __init__(self, env):
        # lista cu numele celor 242 de actiuni, pentru fiecare paznic
        self.labels = {name: env.action_labels(name) for name in env.possible_agents}
        self.zones = {name: env.subnets(name) for name in env.possible_agents}
        self.hosts = {name: [h for h in env.hosts(name) if "router" not in h] for name in env.possible_agents}


    def choose(self, name, obs, mask, rng):
        labels = self.labels[name]
        for z, zone in enumerate(self.zones[name]):
            start = 1 + z * 59
            proc = obs[start + 27:start + 43] 
            zone_hosts = [h for h in self.hosts[name] if zone in h]
            for h, alert in enumerate(proc):
                if alert:
                    i = labels.index(f"Restore {zone_hosts[h]}")
                    if mask[i]:
                        return i
        return labels.index("Sleep")

class RandomNoFirewallBaseline:
    """Ca Random, dar fara actiuni de firewall (Block/AllowTrafficZone)."""

    def __init__(self, env):
        # True pentru actiunile care NU sunt de firewall
        self.allowed = {name: np.array(["Traffic" not in label for label in env.action_labels(name)]) for name in env.possible_agents}

    def choose(self, name, obs, mask, rng):
        valid = np.flatnonzero(mask & self.allowed[name])
        return int(rng.choice(valid))

    


BASELINES = {"sleep": SleepBaseline, "random": RandomBaseline, "react": ReactBaseline, "random_no_firewall": RandomNoFirewallBaseline}


# ---------------------------------------------------------------------------
# Evaluare
# ---------------------------------------------------------------------------

def play_eval_episode(env, policy, seed, steps):
    """Joaca un episod cu `policy` si intoarce scorul oficial (suma recompenselor medii)."""
    rng = np.random.default_rng(seed)
    observations, info = env.reset(seed=seed)
    score = 0.0
    for _ in range(steps):
        actions = {}
        for name in env.agents:
            if not is_agent_free(env, name):        # actiunea de dinainte inca ruleaza
                continue
            mask = np.array(info[name]["action_mask"], dtype=bool)
            actions[name] = policy.choose(name, observations[name], mask, rng)

        observations, rewards, terminated, truncated, info = env.step(actions)
        score += float(np.mean(list(rewards.values())))

        if all(terminated.values()) or all(truncated.values()):
            break
    return score


def eval_worker(task):
    """Un proces separat: isi face mediul lui si joaca un episod."""
    agent_kind, seed, steps = task
    env = make_env(seed, steps)
    policy = BASELINES[agent_kind](env)
    return play_eval_episode(env, policy, seed, steps)


def evaluate(agent_kind, episodes, steps, seed, workers):
    tasks = [(agent_kind, seed + k, steps) for k in range(episodes)]
    if workers > 1:
        with mp.Pool(workers) as pool:
            return pool.map(eval_worker, tasks)
    return [eval_worker(t) for t in tasks]


def main():
    parser = argparse.ArgumentParser("Evaluare baseline-uri CybORG CC4")
    parser.add_argument("--agent", choices=sorted(BASELINES), required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    start = time.time()
    scores = evaluate(args.agent, args.episodes, args.steps, args.seed, args.workers)
    elapsed = time.time() - start

    result = {
        "agent": args.agent,
        "episodes": args.episodes,
        "steps": args.steps,
        "seed": args.seed,
        "mean": mean(scores),
        "stdev": stdev(scores) if len(scores) > 1 else 0.0,
        "min": min(scores),
        "max": max(scores),
        "seconds": round(elapsed, 1),
        "scores": scores,
    }

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.agent}_{args.episodes}ep_{args.steps}steps.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"{args.agent}: medie {result['mean']:.1f} +- {result['stdev']:.1f} "
          f"(min {result['min']:.1f}, max {result['max']:.1f}) "
          f"pe {args.episodes} episoade x {args.steps} pasi, {elapsed:.0f}s -> {path}")


if __name__ == "__main__":
    main()
