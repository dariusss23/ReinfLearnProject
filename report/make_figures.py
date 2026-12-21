"""Graficele pentru raport (etichetele sunt in engleza). Citeste doar fisiere existente (nu ruleaza nimic in CybORG).

Rulare (din folderul ReinfLearnProject):
    python report/make_figures.py

Surse:
    checkpoints/<rulare>/scores.csv   scorul fiecarui episod de antrenare
    results/*.json                    evaluari pe 100 de episoade (seed 10000+), rl/evaluate_agent_v2.py
    checkpoints/eval_local/*.json     aceleasi evaluari pentru modelele noastre + restore_all
Graficele ies in report/figures/. Un grafic cu date lipsa e sarit (cu mesaj), nu se opreste scriptul.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "figures")
CKPT = os.path.join(ROOT, "checkpoints")
EVAL_DIRS = [os.path.join(ROOT, "results"), os.path.join(CKPT, "eval_local")]

# Paleta (categorica, ordine fixa) + culorile de text, fundal alb.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#a3a3a3"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": NEUTRAL, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2,
})

WINDOW = 20      # netezire: media ultimelor 20 de episoade


# ---------------------------------------------------------------------------
# Citirea datelor
# ---------------------------------------------------------------------------

def load_scores(run):
    path = os.path.join(CKPT, run, "scores.csv")
    return np.loadtxt(path, delimiter=",") if os.path.exists(path) else None


def smooth(scores):
    kernel = np.ones(WINDOW) / WINDOW
    return np.convolve(scores, kernel, mode="valid")


def load_eval(filename):
    for folder in EVAL_DIRS:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return None


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("  scris:", os.path.relpath(path, ROOT))


def skip(name, why):
    print(f"  SARIT {name}: {why}")


def reference_line(ax, value, label, color=TEXT2):
    ax.axhline(value, color=color, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(label, xy=(1, value), xycoords=("axes fraction", "data"), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=8, color=TEXT2)


# ---------------------------------------------------------------------------
# 1. Curbele de antrenare: inainte si dupa corectia de discount
# ---------------------------------------------------------------------------

def fig_training_curves():
    name = "fig1_training_curves.png"
    before = [("baseline", "MLP", NEUTRAL), ("potential", "MLP + global shaping", AQUA),
              ("final", "star net + messages", BLUE), ("local", "star net + messages + local shaping", ORANGE)]
    after = [("final_gammafix", "star net + messages", BLUE), ("local_gammafix", "star net + messages + local shaping", ORANGE)]
    if any(load_scores(r) is None for r, _, _ in before + after):
        return skip(name, "lipseste un scores.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    panels = [(axes[0], before, "Without the discount fix"), (axes[1], after, "With the discount fix")]
    for ax, runs, title in panels:
        for run, label, color in runs:
            s = smooth(load_scores(run)[:200])
            ax.plot(np.arange(WINDOW, WINDOW + len(s)), s, color=color, label=label)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Training episode")
        ax.set_xlim(0, 200)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    axes[0].set_ylabel(f"Score (mean of last {WINDOW} episodes)")
    fig.suptitle("PPO training: the discount fix is what makes it learn", x=0.06, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------------------
# 2. Rularea lunga: curba + evaluarile facute pe parcurs
# ---------------------------------------------------------------------------

def fig_long_run():
    name = "fig2_long_run.png"
    scores = load_scores("local_1000")
    if scores is None:
        return skip(name, "lipseste checkpoints/local_1000/scores.csv")
    evals = load_eval("eval_during_training_12seeds.json")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(np.arange(1, len(scores) + 1), scores, color=BLUE, alpha=0.18, linewidth=0.8)
    s = smooth(scores)
    ax.plot(np.arange(WINDOW, WINDOW + len(s)), s, color=BLUE, label=f"training (mean of {WINDOW} episodes)")
    if evals:
        pts = evals["points"]
        ax.errorbar([p["episode"] for p in pts], [p["mean"] for p in pts], yerr=[p["std"] for p in pts],
                    fmt="o", color=ORANGE, markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                    capsize=3, linewidth=1.5, label="evaluation (12 fixed episodes, mean ± std)")
    restore = load_eval("restore_all_100ep.json")
    if restore:
        reference_line(ax, restore["mean"], f"restore_all\n{restore['mean']:.0f}")
    ax.set_ylim(-3000, 0)
    ax.set_xlim(0, len(scores) + 50)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Score")
    ax.set_title("1000-episode run: best around episode 250, then it degrades", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------------------
# 3. Comparatia cu baseline-urile (100 de episoade, aceleasi seed-uri)
# ---------------------------------------------------------------------------

AGENTS = [  # (fisier, eticheta, e agent invatat?)
    ("sleep_100ep_500steps.json", "Sleep", False),
    ("random_100ep_500steps.json", "Random", False),
    ("react_100ep_500steps.json", "React (Restore on suspicious process)", False),
    ("ppo_long_100ep_500steps.json", "PPO, no shaping (1000 ep.)", True),
    ("random_no_firewall_100ep_500steps.json", "Random without Block/Allow", False),
    ("ppo_local_ep250_100ep.json", "PPO + local shaping (ep. 250)", True),
    ("restore_all_100ep.json", "restore_all (heuristic)", False),
]


def fig_baselines():
    name = "fig3_baselines.png"
    rows = [(label, load_eval(f), learned) for f, label, learned in AGENTS]
    missing = [label for label, d, _ in rows if d is None]
    rows = [r for r in rows if r[1] is not None]
    if len(rows) < 2:
        return skip(name, "prea putine evaluari")
    if missing:
        print("  (lipsesc din fig3:", ", ".join(missing) + ")")
    rows.sort(key=lambda r: r[1]["mean"])

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.2))
    y = np.arange(len(rows))
    means = [r[1]["mean"] for r in rows]
    stds = [r[1]["stdev"] for r in rows]
    colors = [BLUE if r[2] else NEUTRAL for r in rows]
    ax.barh(y, means, height=0.6, color=colors, xerr=stds, ecolor=TEXT2,
            error_kw={"linewidth": 1, "capsize": 3})
    for yi, m, sd in zip(y, means, stds):
        ax.annotate(f"{m:.0f} ± {sd:.0f}", xy=(m - sd, yi), xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(min(m - s for m, s in zip(means, stds)) * 1.25, 0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean score over 100 episodes (closer to 0 is better)")
    ax.set_title("Comparison on the same 100 episodes (seeds 10000+, 500 steps)", loc="left")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=NEUTRAL)],
              labels=["learned agent (PPO)", "baseline / heuristic"], loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------------------
# 4. Ablatia: ce aduce fiecare modificare (100 de episoade)
# ---------------------------------------------------------------------------

ABLATION = [  # (fisier, eticheta)
    ("ppo_star_nofix_100ep.json", "no discount fix"),
    ("ppo_star_local_nofix_100ep.json", "no discount fix\n+ local shaping"),
    ("ppo_star_fix_100ep.json", "discount fix"),
    ("ppo_star_local_fix_100ep.json", "discount fix\n+ local shaping"),
]


def fig_ablation():
    name = "fig4_ablation.png"
    rows = [(label, load_eval(f)) for f, label in ABLATION]
    if any(d is None for _, d in rows):
        return skip(name, "lipsesc evaluarile ppo_star_*_100ep.json (python -m rl.eval_checkpoints)")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(rows))
    means = [d["mean"] for _, d in rows]
    stds = [d["stdev"] for _, d in rows]
    ax.bar(x, means, width=0.55, color=[NEUTRAL, NEUTRAL, BLUE, BLUE], yerr=stds, ecolor=TEXT2,
           error_kw={"linewidth": 1, "capsize": 3})
    for xi, m, sd in zip(x, means, stds):
        ax.annotate(f"{m:.0f}", xy=(xi, m - sd), xytext=(0, -4), textcoords="offset points",
                    ha="center", va="top", fontsize=9, color=TEXT)
    restore = load_eval("restore_all_100ep.json")
    if restore:
        reference_line(ax, restore["mean"], f"restore_all\n{restore['mean']:.0f}")
    ax.set_xticks(x, [label for label, _ in rows])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(min(m - s for m, s in zip(means, stds)) * 1.2, 0)
    ax.set_ylabel("Mean score (100 episodes)")
    ax.set_title("Ablation (star network, 200 training episodes)", loc="left")
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------------------
# 5. Ce actiuni alege agentul
# ---------------------------------------------------------------------------

# Ordinea paletei validate (vecinii raman distinctibili, si pentru daltonism).
ACTIONS = [("Restore", BLUE), ("Remove", ORANGE), ("Analyse", AQUA), ("DeployDecoy", YELLOW),
           ("Monitor", MAGENTA), ("Sleep", GREEN), ("BlockTrafficZone", VIOLET), ("AllowTrafficZone", RED)]
LIGHT_FILLS = {ORANGE, AQUA, YELLOW, MAGENTA}     # pe ele textul alb nu se vede: folosim text inchis


def fig_actions():
    name = "fig5_actions.png"
    rows = [(label.replace("\n", " "), load_eval(f)) for f, label in ABLATION]
    rows = [(label, d) for label, d in rows if d is not None and "action_share" in d]
    if not rows:
        return skip(name, "lipsesc procentele de actiuni (python -m rl.eval_checkpoints)")

    fig, ax = plt.subplots(figsize=(9, 0.6 * len(rows) + 1.6))
    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    for action, color in ACTIONS:
        share = np.array([d["action_share"].get(action, 0.0) * 100 for _, d in rows])
        ax.barh(y, share, left=left, height=0.6, color=color, edgecolor="white", linewidth=2, label=action)
        for yi, l, s in zip(y, left, share):
            if s >= 7:
                ax.text(l + s / 2, yi, f"{s:.0f}%", ha="center", va="center", fontsize=8,
                        color=TEXT if color in LIGHT_FILLS else "white")
        left += share
    ax.set_yticks(y, [label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.grid(visible=False)
    ax.set_xlabel("% of the agent's decisions (100 episodes)")
    ax.set_title("What the agent does: the discount fix moves it from traffic actions to Restore/Remove",
                 loc="left")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8)
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------------------
# 6. Distributia scorurilor: PPO vs restore_all
# ---------------------------------------------------------------------------

def fig_distribution():
    name = "fig6_score_distribution.png"
    ppo, restore = load_eval("ppo_local_ep250_100ep.json"), load_eval("restore_all_100ep.json")
    if ppo is None or restore is None:
        return skip(name, "lipseste ppo_local_ep250_100ep.json sau restore_all_100ep.json")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    data = [ppo["scores"], restore["scores"]]
    labels = ["PPO + local shaping\n(ep. 250)", "restore_all\n(heuristic)"]
    rng = np.random.default_rng(0)
    for i, (scores, color) in enumerate(zip(data, [BLUE, NEUTRAL])):
        jitter = rng.uniform(-0.12, 0.12, len(scores))
        ax.scatter(np.full(len(scores), i) + jitter, scores, s=14, color=color, alpha=0.55, linewidths=0)
    ax.boxplot(data, positions=[0, 1], widths=0.45, showfliers=False,
               medianprops={"color": TEXT, "linewidth": 2}, boxprops={"color": TEXT2},
               whiskerprops={"color": TEXT2}, capprops={"color": TEXT2})
    for i, d in enumerate([ppo, restore]):
        ax.annotate(f"mean {d['mean']:.0f}\n± {d['stdev']:.0f}", xy=(i + 0.3, d["mean"]), fontsize=8,
                    color=TEXT, va="center")
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-0.5, 1.8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Score of one episode")
    ax.set_title("Same 100 episodes: PPO is less consistent", loc="left")
    fig.tight_layout()
    save(fig, name)


if __name__ == "__main__":
    print("Graficele merg in", os.path.relpath(OUT, ROOT))
    for make in (fig_training_curves, fig_long_run, fig_baselines, fig_ablation, fig_actions, fig_distribution):
        make()
