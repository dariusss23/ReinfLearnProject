from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

OBS_DIM = 210
ACTION_DIM = 242
NUM_AGENTS = 5

SUBNET_BLOCK = 59
MESSAGE_BITS = 8
HQ_AGENT_IDX = 4
MAX_ZONES = 3
HOSTS_PER_ZONE = 16
NUM_PHASES = 3

ZONES_END = 1 + MAX_ZONES * SUBNET_BLOCK
MSG_DIM = NUM_AGENTS * MESSAGE_BITS
STATE_DIM = ZONES_END + MSG_DIM + NUM_AGENTS

SUBNET_NAMES = sorted([
    "admin_network_subnet", "contractor_network_subnet", "internet_subnet",
    "office_network_subnet", "operational_zone_a_subnet", "operational_zone_b_subnet",
    "public_access_zone_subnet", "restricted_zone_a_subnet", "restricted_zone_b_subnet",
])
NUM_SUBNETS = len(SUBNET_NAMES)

AGENT_ZONES = [
    ["restricted_zone_a_subnet"],
    ["operational_zone_a_subnet"],
    ["restricted_zone_b_subnet"],
    ["operational_zone_b_subnet"],
    ["admin_network_subnet", "office_network_subnet", "public_access_zone_subnet"],
]

HOST_ACTIONS = ("Analyse", "Remove", "Restore", "DeployDecoy")
TRAFFIC_ACTIONS = ("AllowTrafficZone", "BlockTrafficZone")
GLOBAL_ACTIONS = ("Monitor", "Sleep")


def build_action_layout(agent_idx):
    zones = AGENT_ZONES[agent_idx]
    layout = []

    def per_host(kind):
        for z in range(len(zones)):
            for h in range(HOSTS_PER_ZONE):
                layout.append(("host", kind, z, h))

    per_host("Analyse")
    layout.append(("global", "Monitor"))
    per_host("Remove")
    per_host("Restore")
    layout.append(("global", "Sleep"))
    for kind in TRAFFIC_ACTIONS:
        for z, zone in enumerate(zones):
            for s, subnet in enumerate(SUBNET_NAMES):
                if subnet != zone:
                    layout.append(("traffic", kind, z, s))
    per_host("DeployDecoy")
    layout += [("pad",)] * (ACTION_DIM - len(layout))
    return layout


ACTION_LAYOUTS = [build_action_layout(i) for i in range(NUM_AGENTS)]

_N_HOST = MAX_ZONES * HOSTS_PER_ZONE * len(HOST_ACTIONS)
_N_TRAFFIC = MAX_ZONES * len(TRAFFIC_ACTIONS) * NUM_SUBNETS
_PAD = _N_HOST + _N_TRAFFIC + len(GLOBAL_ACTIONS)


def _canonical_index(entry):
    if entry[0] == "host":
        _, kind, z, h = entry
        return (z * HOSTS_PER_ZONE + h) * len(HOST_ACTIONS) + HOST_ACTIONS.index(kind)
    if entry[0] == "traffic":
        _, kind, z, s = entry
        return _N_HOST + (z * len(TRAFFIC_ACTIONS) + TRAFFIC_ACTIONS.index(kind)) * NUM_SUBNETS + s
    if entry[0] == "global":
        return _N_HOST + _N_TRAFFIC + GLOBAL_ACTIONS.index(entry[1])
    return _PAD


CANON_INDEX = torch.tensor([[_canonical_index(e) for e in layout] for layout in ACTION_LAYOUTS],
                           dtype=torch.long)

ANALYSE_POS = torch.full((NUM_AGENTS, MAX_ZONES, HOSTS_PER_ZONE), ACTION_DIM - 1, dtype=torch.long)
for _a, _layout in enumerate(ACTION_LAYOUTS):
    for _pos, _e in enumerate(_layout):
        if _e[0] == "host" and _e[1] == "Analyse":
            ANALYSE_POS[_a, _e[2], _e[3]] = _pos


def verify_action_layout(env):
    for i, name in enumerate(sorted(env.possible_agents)):
        zones = AGENT_ZONES[i]
        if list(env.subnets(name)) != zones:
            raise RuntimeError(f"{name}: zone {env.subnets(name)}, asteptat {zones}")
        hosts = [h for h in env.hosts(name) if "router" not in h]
        labels = env.action_labels(name)
        for pos, entry in enumerate(ACTION_LAYOUTS[i]):
            label = labels[pos].replace("[Invalid] ", "")
            if entry[0] == "host":
                ok = label == f"{entry[1]} {hosts[entry[2] * HOSTS_PER_ZONE + entry[3]]}"
            elif entry[0] == "traffic":
                ok = (label.startswith(f"{entry[1]} {zones[entry[2]]} (")
                      and f"<- {SUBNET_NAMES[entry[3]]} (" in label)
            elif entry[0] == "global":
                ok = label == entry[1]
            else:
                ok = label.startswith("[Padding]")
            if not ok:
                raise RuntimeError(f"{name} pozitia {pos}: mediul are '{labels[pos]}', harta zice {entry}")


MANY_SUSPICIOUS = 3


def build_message(obs: np.ndarray, agent_idx: int) -> np.ndarray:
    obs = np.asarray(obs)
    msg = np.zeros(MESSAGE_BITS, dtype=bool)
    suspicious = 0
    for z in range(len(AGENT_ZONES[agent_idx])):
        block = obs[1 + z * SUBNET_BLOCK: 1 + (z + 1) * SUBNET_BLOCK]
        proc = block[27:27 + HOSTS_PER_ZONE] > 0
        conn = block[43:43 + HOSTS_PER_ZONE] > 0
        msg[2 * z] = proc.any()
        msg[2 * z + 1] = conn.any()
        suspicious += int((proc | conn).sum())
    msg[6] = suspicious >= MANY_SUSPICIOUS
    msg[7] = True
    return msg


CARD = 64
HOST_DIM = 3
ZONE_INFO_DIM = NUM_PHASES + 3 * NUM_SUBNETS + MSG_DIM


def small_net(inputs, outputs, positive=True):
    layers = [nn.Linear(inputs, CARD), nn.ReLU(), nn.Linear(CARD, outputs)]
    if positive:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def repeat_for_each_host(x):
    return x.unsqueeze(-2).expand(*x.shape[:-1], HOSTS_PER_ZONE, x.shape[-1])


def repeat_for_each_zone(x):
    return x.unsqueeze(-2).expand(*x.shape[:-1], MAX_ZONES, x.shape[-1])


def average_of(cards, keep, dim):
    keep = keep.unsqueeze(-1).float()
    return (cards * keep).sum(dim) / keep.sum(dim).clamp(min=1)


def maximum_of(cards, keep, dim):
    return cards.masked_fill(~keep.unsqueeze(-1), 0.0).max(dim).values


def split_state(states, masks):
    B = states.shape[0]
    agent_idx = states[:, ZONES_END + MSG_DIM:].argmax(dim=-1)
    phase = F.one_hot(states[:, 0].long().clamp(0, NUM_PHASES - 1), NUM_PHASES).float()
    messages = states[:, ZONES_END:ZONES_END + MSG_DIM]

    zones = states[:, 1:ZONES_END].reshape(B, MAX_ZONES, SUBNET_BLOCK)
    subnet_info = zones[:, :, 0:27]
    suspicious_process = zones[:, :, 27:43]
    suspicious_connection = zones[:, :, 43:59]

    analyse_positions = ANALYSE_POS[agent_idx].reshape(B, -1)
    host_exists = masks.gather(1, analyse_positions).reshape(B, MAX_ZONES, HOSTS_PER_ZONE)

    hosts = torch.stack([suspicious_process, suspicious_connection, host_exists.float()], dim=-1)
    zone_info = torch.cat([repeat_for_each_zone(phase),
                           subnet_info,
                           repeat_for_each_zone(messages)], dim=-1)

    is_hq = (agent_idx == HQ_AGENT_IDX).unsqueeze(1)
    zone_used = (torch.arange(MAX_ZONES) == 0) | is_hq
    return agent_idx, hosts, zone_info, host_exists, zone_used


class StarTrunk(nn.Module):

    def __init__(self):
        super().__init__()
        self.host_net = small_net(HOST_DIM + ZONE_INFO_DIM, CARD)
        self.zone_info_net = small_net(ZONE_INFO_DIM, CARD)
        self.zone_net = small_net(3 * CARD, CARD)
        self.agent_net = small_net(CARD + NUM_AGENTS, CARD)

    def forward(self, states, masks):
        agent_idx, hosts, zone_info, host_exists, zone_used = split_state(states, masks)

        host_input = torch.cat([hosts, repeat_for_each_host(zone_info)], dim=-1)
        host_cards = self.host_net(host_input)

        hosts_average = average_of(host_cards, host_exists, dim=-2)
        hosts_maximum = maximum_of(host_cards, host_exists, dim=-2)
        zone_info_card = self.zone_info_net(zone_info)
        zone_input = torch.cat([hosts_average, hosts_maximum, zone_info_card], dim=-1)
        zone_cards = self.zone_net(zone_input)

        zones_average = average_of(zone_cards, zone_used, dim=-2)
        who_am_i = F.one_hot(agent_idx, NUM_AGENTS).float()
        agent_card = self.agent_net(torch.cat([zones_average, who_am_i], dim=-1))

        return agent_idx, host_cards, zone_cards, agent_card, zone_info


class StarPolicyNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.trunk = StarTrunk()
        self.host_head = small_net(3 * CARD, len(HOST_ACTIONS), positive=False)
        self.traffic_head = small_net(2 * CARD + ZONE_INFO_DIM,
                                      len(TRAFFIC_ACTIONS) * NUM_SUBNETS, positive=False)
        self.global_head = small_net(CARD, len(GLOBAL_ACTIONS), positive=False)

    def forward(self, states, masks):
        agent_idx, host_cards, zone_cards, agent_card, zone_info = self.trunk(states, masks)

        host_input = torch.cat([host_cards,
                                repeat_for_each_host(zone_cards),
                                repeat_for_each_host(repeat_for_each_zone(agent_card))], dim=-1)
        host_scores = self.host_head(host_input)

        traffic_input = torch.cat([zone_cards, zone_info, repeat_for_each_zone(agent_card)], dim=-1)
        traffic_scores = self.traffic_head(traffic_input)

        global_scores = self.global_head(agent_card)

        return to_environment_order(agent_idx, host_scores, traffic_scores, global_scores)


def to_environment_order(agent_idx, host_scores, traffic_scores, global_scores):
    B = agent_idx.shape[0]
    all_scores = torch.cat([host_scores.reshape(B, -1),
                            traffic_scores.reshape(B, -1),
                            global_scores,
                            torch.zeros(B, 1)], dim=-1)
    return all_scores.gather(1, CANON_INDEX[agent_idx])


class StarValueNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.trunk = StarTrunk()
        self.head = small_net(CARD, 1, positive=False)

    def forward(self, states, masks):
        _, _, _, agent_card, _ = self.trunk(states, masks)
        return self.head(agent_card).squeeze(-1)


def build_state(obs: np.ndarray, agent_idx: int) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float32)
    zones_end = 1 + len(AGENT_ZONES[agent_idx]) * SUBNET_BLOCK

    state = np.zeros(STATE_DIM, dtype=np.float32)
    state[:zones_end] = obs[:zones_end]

    received = obs[zones_end:zones_end + (NUM_AGENTS - 1) * MESSAGE_BITS].reshape(NUM_AGENTS - 1, MESSAGE_BITS)
    senders = [k for k in range(NUM_AGENTS) if k != agent_idx]
    for slot, sender in enumerate(senders):
        start = ZONES_END + sender * MESSAGE_BITS
        state[start:start + MESSAGE_BITS] = received[slot]

    state[ZONES_END + MSG_DIM + agent_idx] = 1.0
    return state


class PPOAgent:
    def __init__(self,
                 gamma=0.99,
                 lam=0.95,
                 clip_eps=0.2,
                 lr=3e-4,
                 train_iters=10,
                 minibatch_size=256,
                 entropy_coef=0.01,
                 max_grad_norm=0.5):

        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.train_iters = train_iters
        self.minibatch_size = minibatch_size
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        self.config = dict(gamma=gamma, lam=lam, clip_eps=clip_eps, lr=lr,
                           train_iters=train_iters, minibatch_size=minibatch_size,
                           entropy_coef=entropy_coef, max_grad_norm=max_grad_norm)

        self.policy = StarPolicyNet()
        self.value_fn = StarValueNet()

        self.opt_policy = optim.Adam(self.policy.parameters(), lr=lr)
        self.opt_value = optim.Adam(self.value_fn.parameters(), lr=lr)

    @staticmethod
    def _masked_dist(logits, mask):
        logits = logits.masked_fill(~mask, float("-inf"))
        return torch.distributions.Categorical(logits=logits)

    @torch.no_grad()
    def act(self, states, masks, greedy=False):
        s = torch.as_tensor(np.asarray(states), dtype=torch.float32)
        m = torch.as_tensor(np.asarray(masks), dtype=torch.bool)
        single = s.dim() == 1
        if single:
            s, m = s.unsqueeze(0), m.unsqueeze(0)

        dist = self._masked_dist(self.policy(s, m), m)
        action = dist.probs.argmax(-1) if greedy else dist.sample()
        logp = dist.log_prob(action)
        value = self.value_fn(s, m)

        if single:
            return action.item(), logp.item(), value.item()
        return action.numpy(), logp.numpy(), value.numpy()

    @torch.no_grad()
    def value(self, state, mask):
        s = torch.as_tensor(np.asarray(state), dtype=torch.float32).unsqueeze(0)
        m = torch.as_tensor(np.asarray(mask), dtype=torch.bool).unsqueeze(0)
        return self.value_fn(s, m).item()

    def compute_gae(self, rewards, values, next_value, dones, durations=None):
        """durations[t] = cati pasi de simulare a durat decizia t (Restore = 5, Monitor = 1...).
        Discount-ul pana la urmatoarea decizie e gamma ** durata, nu gamma: altfel actiunile
        lungi ar fi dezavantajate (viitorul lor ar fi discountat mai putin per pas).
        Fara durations, fiecare decizie conteaza ca un pas (comportamentul vechi)."""
        values = list(values) + [next_value]
        advantages = []
        gae = 0.0

        for t in reversed(range(len(rewards))):
            g = self.gamma ** durations[t] if durations is not None else self.gamma
            delta = rewards[t] + g * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + g * self.lam * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values[:-1])]

        return (torch.tensor(advantages, dtype=torch.float32),
                torch.tensor(returns, dtype=torch.float32))

    def update(self, batch):
        obs = batch["obs"]
        masks = batch["masks"]
        actions = batch["actions"]
        logp_old = batch["logp_old"]
        returns = batch["returns"]
        advantages = batch["advantages"]
        dataset_size = len(obs)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}

        for _ in range(self.train_iters):
            idx = np.random.permutation(dataset_size)

            for start in range(0, dataset_size, self.minibatch_size):
                batch_idx = idx[start:start + self.minibatch_size]

                b_obs = obs[batch_idx]
                b_masks = masks[batch_idx]
                b_actions = actions[batch_idx]
                b_logp_old = logp_old[batch_idx]
                b_adv = advantages[batch_idx]
                b_returns = returns[batch_idx]

                dist = self._masked_dist(self.policy(b_obs, b_masks), b_masks)
                new_logp = dist.log_prob(b_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - b_logp_old)
                clipped = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)

                policy_loss = -torch.min(ratio * b_adv, clipped * b_adv).mean()
                actor_loss = policy_loss - self.entropy_coef * entropy

                value_pred = self.value_fn(b_obs, b_masks)
                value_loss = (b_returns - value_pred).pow(2).mean()

                self.opt_policy.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.opt_policy.step()

                self.opt_value.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.value_fn.parameters(), self.max_grad_norm)
                self.opt_value.step()

                with torch.no_grad():
                    stats["policy_loss"].append(policy_loss.item())
                    stats["value_loss"].append(value_loss.item())
                    stats["entropy"].append(entropy.item())
                    stats["approx_kl"].append((b_logp_old - new_logp).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > self.clip_eps).float().mean().item())

        return {k: float(np.mean(v)) for k, v in stats.items()}

    def save(self, path, **extra):
        torch.save({
            "config": self.config,
            "policy": self.policy.state_dict(),
            "value_fn": self.value_fn.state_dict(),
            "opt_policy": self.opt_policy.state_dict(),
            "opt_value": self.opt_value.state_dict(),
            **extra,
        }, path)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cpu")
        agent = cls(**ckpt["config"])
        agent.policy.load_state_dict(ckpt["policy"])
        agent.value_fn.load_state_dict(ckpt["value_fn"])
        agent.opt_policy.load_state_dict(ckpt["opt_policy"])
        agent.opt_value.load_state_dict(ckpt["opt_value"])
        return agent, ckpt


class RolloutBuffer:
    KEYS = ("obs", "masks", "actions", "logp_old", "values", "rewards")

    def __init__(self, agent: PPOAgent):
        self.agent = agent
        self.clear()

    def clear(self):
        self._open = {}
        self._done = {k: [] for k in ("obs", "masks", "actions", "logp_old", "advantages", "returns")}

    def add(self, agent_name, state, mask, action, logp, value):
        traj = self._open.setdefault(agent_name, {k: [] for k in self.KEYS})
        traj["obs"].append(np.array(state, dtype=np.float32))
        traj["masks"].append(np.array(mask, dtype=bool))
        traj["actions"].append(int(action))
        traj["logp_old"].append(float(logp))
        traj["values"].append(float(value))
        traj["rewards"].append(0.0)

    def add_reward(self, agent_name, reward):
        if agent_name in self._open:
            self._open[agent_name]["rewards"][-1] += float(reward)

    def end_episode(self):
        for traj in self._open.values():
            dones = [0.0] * len(traj["rewards"])
            dones[-1] = 1.0
            advantages, returns = self.agent.compute_gae(traj["rewards"], traj["values"], 0.0, dones)

            self._done["obs"].extend(traj["obs"])
            self._done["masks"].extend(traj["masks"])
            self._done["actions"].extend(traj["actions"])
            self._done["logp_old"].extend(traj["logp_old"])
            self._done["advantages"].extend(advantages.tolist())
            self._done["returns"].extend(returns.tolist())
        self._open = {}

    def __len__(self):
        return len(self._done["actions"])

    def get_batch(self):
        if self._open:
            raise RuntimeError("Apeleaza end_episode() inainte de get_batch().")
        if not len(self):
            raise RuntimeError("Bufferul este gol.")
        return {
            "obs": torch.as_tensor(np.stack(self._done["obs"])),
            "masks": torch.as_tensor(np.stack(self._done["masks"])),
            "actions": torch.tensor(self._done["actions"], dtype=torch.long),
            "logp_old": torch.tensor(self._done["logp_old"], dtype=torch.float32),
            "advantages": torch.tensor(self._done["advantages"], dtype=torch.float32),
            "returns": torch.tensor(self._done["returns"], dtype=torch.float32),
        }
