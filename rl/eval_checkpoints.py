"""Evalueaza modele PPO pe aceleasi 100 de episoade ca rl/evaluate_agent_v2.py (seed 10000 + k, 500 pasi,
politica stocastica, mesaje intre paznici) si numara ce actiuni alege agentul.
Rulare (din ReinfLearnProject): python -m rl.eval_checkpoints
Modelele sunt in checkpoints/ (doar local, nu in git)."""
import collections, json, multiprocessing as mp, os, time
import numpy as np, torch
from rl.evaluate_agent_v2 import PPOPolicy, play_eval_episode
from rl.train_agent import make_env

OUT = "results"
SEED0, EPISODES, STEPS = 10000, 100, 500
MODELS = {   # nume -> (model, descriere)
    "star_nofix":         ("checkpoints/final/latest.pt",          "stea + mesaje, fara corectia de discount, fara shaping (200 ep)"),
    "star_local_nofix":   ("checkpoints/local/latest.pt",          "stea + mesaje + shaping local, fara corectia de discount (200 ep)"),
    "star_fix":           ("checkpoints/final_gammafix/latest.pt", "stea + mesaje, cu corectia de discount, fara shaping (200 ep)"),
    "star_local_fix":     ("checkpoints/local_gammafix/latest.pt", "stea + mesaje + shaping local + corectia de discount (200 ep)"),
    "star_local_fix_ep250": ("checkpoints/local_1000_snapshots/ep250_latest_eval-611.pt", "ca star_local_fix, ~ep 250 din rularea de 1000"),
}

def worker(task):
    name, seed = task
    path = MODELS[name][0]
    env = make_env(seed, STEPS)
    torch.set_num_threads(1)
    torch.manual_seed(seed)              # exact ca eval_worker din evaluate_agent_v2
    env.reset(seed=seed)
    policy = PPOPolicy(env, path, greedy=False)
    counts = collections.Counter()
    labels = {a: env.action_labels(a) for a in env.possible_agents}
    choose = policy.choose
    def counting_choose(agent_name, obs, mask):
        action = choose(agent_name, obs, mask)
        counts[labels[agent_name][action].replace("[Invalid] ", "").split(" ")[0]] += 1
        return action
    policy.choose = counting_choose
    return name, play_eval_episode(env, policy, seed, STEPS), counts

if __name__ == "__main__":
    for name in MODELS:
        start = time.time()
        with mp.Pool(11) as pool:
            res = pool.map(worker, [(name, SEED0 + k) for k in range(EPISODES)])
        scores = [s for _, s, _ in res]
        counts = sum((c for _, _, c in res), collections.Counter())
        total = sum(counts.values())
        out = {"agent": "ppo", "name": name, "model": MODELS[name][0], "description": MODELS[name][1],
               "episodes": EPISODES, "steps": STEPS, "seed": SEED0, "greedy": False,
               "mean": float(np.mean(scores)), "stdev": float(np.std(scores, ddof=1)),
               "min": min(scores), "max": max(scores), "seconds": round(time.time() - start, 1),
               "action_share": {k: v / total for k, v in counts.most_common()}, "scores": scores}
        json.dump(out, open(os.path.join(OUT, f"ppo_{name}_100ep.json"), "w"), indent=2)
        print(f"{name:22s} {out['mean']:8.1f} +- {out['stdev']:6.1f}  ({out['seconds']:.0f}s)", flush=True)
