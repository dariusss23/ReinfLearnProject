# Final model

`final_ppo_local_ep250.pt` is the best trained agent of the project.

| | |
|---|---|
| Algorithm | PPO with action masking, shared star network + 8-bit messages between the 5 blue agents (`rl/agent.py`) |
| Training | `rl/configs/local_1000.yaml`: local per-zone reward shaping + per-step discount fix, seed 0 |
| Checkpoint | snapshot around training episode 250 of the 1000-episode run (the run peaks there and degrades afterwards, see `report/figures/fig2_long_run.png`) |
| Score | **-671 ± 179** (mean ± std over 100 episodes, seeds 10000-10099, 500 steps, stochastic policy) |
| Reference | `restore_all` heuristic -586 ± 33, random -5044 ± 869, sleep -6626 ± 1277 on the same episodes |

Evaluate it (from `ReinfLearnProject`):

```bash
python -m rl.evaluate_agent_v2 --agent ppo --model models/final_ppo_local_ep250.pt --seed 10000
```

Use the default stochastic policy: with `--greedy` the agent scores much worse (around -5000 to -7000),
because its probability for Restore is spread over many hosts.

Load it in code:

```python
from rl.agent import PPOAgent
agent, checkpoint = PPOAgent.load("models/final_ppo_local_ep250.pt")
```

Note: `*.pt` files are ignored in `.gitignore`; this one was added on purpose with `git add -f`.
