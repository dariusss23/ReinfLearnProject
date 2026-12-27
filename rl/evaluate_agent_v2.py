"""Evaluare si baseline-uri.

Rulare (din folderul ReinfLearnProject):
    python -m rl.evaluate_agent_v2 --agent sleep
    python -m rl.evaluate_agent_v2 --agent random
    python -m rl.evaluate_agent_v2 --agent ppo --model checkpoints/long/best.pt --seed 10000
    python -m rl.evaluate_agent_v2 --agent ppo --model checkpoints/analyse_local/best.pt --seed 10000 --shield
        (--shield: fara Restore pe calculatoare fara niciun semn, vezi HostTracker.shield din rl/observations.py)
    python -m rl.evaluate_agent_v2 --agent sleep --episodes 5 --steps 50   # test rapid

Ce este un baseline?
    Un agent foarte simplu, fara invatare, cu care comparam agentul PPO.
    Daca PPO nu bate nici agentul care nu face nimic, nu a invatat nimic util.

    - sleep:  toti paznicii stau degeaba (actiunea Sleep) la fiecare pas.
              Arata cat de rau e scorul daca red ataca nestingherit.
    - random: fiecare paznic alege o actiune valida la intamplare.
              Arata ce scor iese din "actiuni fara cap"; de obicei e mai rau
              decat sleep, pentru ca blocheaza trafic si deranjeaza utilizatorii.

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
import torch

from rl.agent import PPOAgent
from rl.observations import HOST_DIM, TRACK_DIM, ZONE_INFO_DIM, HostTracker, build_message, build_state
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

    def choose(self, name, mask, rng):
        return self.sleep_index[name]


class RandomBaseline:
    """Alege la intamplare (uniform) una dintre actiunile valide."""

    def __init__(self, env):
        pass

    def choose(self, name, mask, rng):
        valid = np.flatnonzero(mask)
        return int(rng.choice(valid))


BASELINES = {"sleep": SleepBaseline, "random": RandomBaseline}


def load_agent(model_path):
    """Incarca modelul; dupa marimea primului strat vedem daca are sau nu memorie."""
    weights = torch.load(model_path, map_location="cpu")["policy"]
    inputs = weights["trunk.host_net.0.weight"].shape[1]
    agent = PPOAgent(memory=(inputs == HOST_DIM + TRACK_DIM + ZONE_INFO_DIM))
    agent.load(model_path)
    return agent


class PPOPolicy:
    """Agentul antrenat: acelasi model pentru toti paznicii, cu mesaje si memorie ca la antrenare."""

    def __init__(self, env, model_path, greedy, shield=False):
        self.agent = load_agent(model_path)
        self.greedy = greedy
        self.shield = shield
        self.index = {name: i for i, name in enumerate(sorted(env.possible_agents))}
        self.reset(env)

    def reset(self, env):
        """Memorie goala la inceputul fiecarui episod (dupa env.reset)."""
        self.trackers = {name: HostTracker(env, name, i) for name, i in self.index.items()}

    def observe(self, env, observations):
        """La fiecare pas, pentru toti paznicii (si cei ocupati): actualizeaza memoria."""
        for name, tracker in self.trackers.items():
            tracker.observe(env, observations[name])

    def choose(self, name, obs, mask):
        tracker = self.trackers[name]
        state = build_state(obs, self.index[name], tracker if self.agent.memory else None)
        if self.shield:
            mask = tracker.shield(mask)
        action, _, _ = self.agent.act(state, mask, deterministic=self.greedy)
        tracker.record_action(action)
        return action

    def messages(self, observations):
        return {name: build_message(observations[name], i) for name, i in self.index.items()}


# ---------------------------------------------------------------------------
# Evaluare
# ---------------------------------------------------------------------------

def play_eval_episode(env, policy, seed, steps):
    """Joaca un episod cu `policy` si intoarce scorul oficial (suma recompenselor medii)."""
    rng = np.random.default_rng(seed)
    observations, info = env.reset(seed=seed)
    if isinstance(policy, PPOPolicy):
        policy.reset(env)
    score = 0.0
    for _ in range(steps):
        if isinstance(policy, PPOPolicy):
            policy.observe(env, observations)
        actions = {}
        for name in sorted(env.agents):        # ordine fixa, ca scorurile sa fie repetabile
            if not is_agent_free(env, name):        # actiunea de dinainte inca ruleaza
                continue
            mask = np.array(info[name]["action_mask"], dtype=bool)
            if isinstance(policy, PPOPolicy):
                actions[name] = policy.choose(name, observations[name], mask)
            else:
                actions[name] = policy.choose(name, mask, rng)

        messages = policy.messages(observations) if isinstance(policy, PPOPolicy) else None
        observations, rewards, terminated, truncated, info = env.step(actions, messages=messages)
        score += float(np.mean(list(rewards.values())))

        if all(terminated.values()) or all(truncated.values()):
            break
    return score


def eval_worker(task):
    """Un proces separat: isi face mediul lui si joaca un episod."""
    agent_kind, seed, steps, model_path, greedy, shield = task
    env = make_env(seed, steps)
    if agent_kind == "ppo":
        torch.set_num_threads(1)
        torch.manual_seed(seed)          # aceleasi rezultate la fiecare rulare
        env.reset(seed=seed)
        policy = PPOPolicy(env, model_path, greedy, shield)
    else:
        policy = BASELINES[agent_kind](env)
    return play_eval_episode(env, policy, seed, steps)


def evaluate(agent_kind, episodes, steps, seed, workers, model_path=None, greedy=False, shield=False):
    tasks = [(agent_kind, seed + k, steps, model_path, greedy, shield) for k in range(episodes)]
    print(f"Evaluez {agent_kind}: {episodes} episoade x {steps} pasi, {workers} workeri. "
          f"Prima linie apare dupa cateva minute.", flush=True)
    if workers > 1:
        with mp.Pool(workers) as pool:
            return collect(pool.imap(eval_worker, tasks), episodes)
    return collect(map(eval_worker, tasks), episodes)


def collect(results, total):
    """Strange scorurile si afiseaza progresul dupa fiecare episod terminat."""
    scores = []
    start = time.time()
    for score in results:
        scores.append(score)
        done = len(scores)
        elapsed = time.time() - start
        print(f"[{done:3d}/{total}]  scor {score:8.1f}   medie {mean(scores):8.1f}   "
              f"timp {elapsed / 60:5.1f} min   ramas~{elapsed / done * (total - done) / 60:5.1f} min",
              flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser("Evaluare CybORG CC4")
    parser.add_argument("--agent", choices=sorted(BASELINES) + ["ppo"], required=True)
    parser.add_argument("--model", default="checkpoints/long/best.pt", help="doar pentru --agent ppo")
    parser.add_argument("--greedy", action="store_true", help="ppo alege mereu actiunea cea mai probabila")
    parser.add_argument("--shield", action="store_true", help="ppo: fara Restore pe calculatoare fara niciun semn")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    start = time.time()
    scores = evaluate(args.agent, args.episodes, args.steps, args.seed, args.workers,
                      args.model, args.greedy, args.shield)
    elapsed = time.time() - start

    result = {
        "agent": args.agent,
        "episodes": args.episodes,
        "steps": args.steps,
        "seed": args.seed,
        "model": args.model if args.agent == "ppo" else None,
        "greedy": args.greedy,
        "shield": args.shield,
        "mean": mean(scores),
        "stdev": stdev(scores) if len(scores) > 1 else 0.0,
        "min": min(scores),
        "max": max(scores),
        "seconds": round(elapsed, 1),
        "scores": scores,
    }

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.agent}{'_greedy' if args.greedy else ''}{'_shield' if args.shield else ''}_{args.episodes}ep_{args.steps}steps.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"{args.agent}: medie {result['mean']:.1f} +- {result['stdev']:.1f} "
          f"(min {result['min']:.1f}, max {result['max']:.1f}) "
          f"pe {args.episodes} episoade x {args.steps} pasi, {elapsed:.0f}s -> {path}")


if __name__ == "__main__":
    main()
