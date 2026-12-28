"""Compara doi agenti evaluati pe ACELEASI episoade, cu bootstrap pe diferente.

Pentru fiecare pereche (A, B):
  1. diferenta pe fiecare episod: d_i = scor_A_i - scor_B_i  (pozitiv = A mai bun)
  2. bootstrap: tragem la intamplare, cu repetare, 100 de diferente din cele 100,
     calculam media; repetam de 10 000 de ori
  3. sortam cele 10 000 de medii si taiem 2,5% la fiecare capat
     -> intervalul de incredere 95%

Rulare:
    python -m rl.compare_bootstrap
"""

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
N_RESAMPLES = 10_000
SEED = 0

AGENTS = {
    "final": "simplu_best/ppo_shield_100ep_500steps.json",
    "restore_all": "restore_all_100ep.json",
    "memory": "analyse_100ep_500steps.json",
    "memory_shield": "analyse_shield_100ep_500steps.json",
    "ep250": "ppo_local_ep250_100ep.json",
}

# (A, B): cat de mult e A mai bun decat B
PAIRS = [
    ("final", "restore_all"),
    ("memory", "ep250"),
    ("memory_shield", "memory"),
    ("final", "memory_shield"),
]


def load_scores(name):
    data = json.loads((RESULTS / AGENTS[name]).read_text())
    assert data["seed"] == 10000 and data["episodes"] == 100, name
    return np.array(data["scores"], dtype=float)


def bootstrap_mean_ci(values, rng):
    """Intervalul de incredere 95% pentru medie, prin bootstrap (percentile)."""
    idx = rng.integers(0, len(values), size=(N_RESAMPLES, len(values)))
    means = values[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return values.mean(), low, high


def main():
    rng = np.random.default_rng(SEED)

    print("Media fiecarui agent (IC 95% bootstrap):")
    for name in AGENTS:
        mean, low, high = bootstrap_mean_ci(load_scores(name), rng)
        print(f"  {name:14s} {mean:8.1f}   [{low:8.1f}, {high:8.1f}]")

    print("\nDiferente pereche, A - B (pozitiv = A mai bun):")
    for a, b in PAIRS:
        diff = load_scores(a) - load_scores(b)
        mean, low, high = bootstrap_mean_ci(diff, rng)
        wins = int((diff > 0).sum())
        verdict = "A mai bun" if low > 0 else ("B mai bun" if high < 0 else "nu se poate spune")
        print(f"  {a:14s} - {b:12s} {mean:+8.1f}   [{low:+8.1f}, {high:+8.1f}]"
              f"   A castiga in {wins}/100   -> {verdict}")


if __name__ == "__main__":
    main()
