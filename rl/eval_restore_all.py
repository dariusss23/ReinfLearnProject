"""Rulare (din ReinfLearnProject): python -m rl.eval_restore_all results/restore_all_100ep.json

Euristica restore_all: fiecare paznic face Restore pe calculatoarele lui, pe rand (round-robin).
Evaluare pe aceleasi episoade ca rl/evaluate_agent_v2.py: seed 10000 + k, k = 0..99, 500 pasi."""
import collections, json, multiprocessing as mp, sys, time
import numpy as np
from rl.train_agent import make_env, is_agent_free

def run(seed):
    env = make_env(seed, 500)
    obs, info = env.reset(seed=seed)
    labels = {a: env.action_labels(a) for a in env.possible_agents}
    restores = {a: [i for i, l in enumerate(labels[a]) if l.startswith("Restore ")] for a in env.possible_agents}
    turn = collections.defaultdict(int)
    score = 0.0
    for _ in range(500):
        acts = {}
        for a in env.agents:
            if not is_agent_free(env, a):
                continue
            valid = [i for i in restores[a] if info[a]["action_mask"][i]]
            acts[a] = valid[turn[a] % len(valid)]
            turn[a] += 1
        obs, r, te, tr, info = env.step(acts)
        score += float(np.mean(list(r.values())))
        if all(te.values()) or all(tr.values()):
            break
    return score

if __name__ == "__main__":
    seed0, episodes = 10000, 100
    start = time.time()
    with mp.Pool(11) as pool:
        scores = pool.map(run, [seed0 + k for k in range(episodes)])
    res = {"agent": "restore_all", "episodes": episodes, "steps": 500, "seed": seed0,
           "mean": float(np.mean(scores)), "stdev": float(np.std(scores, ddof=1)),
           "min": min(scores), "max": max(scores), "seconds": round(time.time() - start, 1), "scores": scores}
    json.dump(res, open(sys.argv[1], "w"), indent=2)
    print(f"restore_all: medie {res['mean']:.1f} +- {res['stdev']:.1f} pe {episodes} episoade, {res['seconds']:.0f}s")
