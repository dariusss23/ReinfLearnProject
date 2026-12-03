
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

OBS_DIM = 210          # observatia data de mediu (cu pad_spaces=True)
ACTION_DIM = 242
NUM_AGENTS = 5

# ---------------------------------------------------------------------------
# Structura observatiei si a actiunilor (verificata pe mediu cu verify_action_layout)
# ---------------------------------------------------------------------------
SUBNET_BLOCK = 59      # numere pe zona: 9 + 9 + 9 + 16 + 16
MESSAGE_BITS = 8       # un mesaj = 8 biti
HQ_AGENT_IDX = 4       # blue_agent_4 apara 3 zone, ceilalti cate una
MAX_ZONES = 3
HOSTS_PER_ZONE = 16    # 6 servere + 10 utilizatori (sloturi, unele pot lipsi)
NUM_PHASES = 3

# State-ul (vezi build_state):
#   [faza (1)][3 zone x 59 (177)][mesaje de la paznicii 0..4, 5 x 8 (40)][cine sunt eu (5)]
ZONES_END = 1 + MAX_ZONES * SUBNET_BLOCK            # 178
MSG_DIM = NUM_AGENTS * MESSAGE_BITS                 # 40
STATE_DIM = ZONES_END + MSG_DIM + NUM_AGENTS        # 223

# Cele 9 subretele, in ordine alfabetica (asa le ordoneaza si mediul).
SUBNET_NAMES = sorted([
    "admin_network_subnet", "contractor_network_subnet", "internet_subnet",
    "office_network_subnet", "operational_zone_a_subnet", "operational_zone_b_subnet",
    "public_access_zone_subnet", "restricted_zone_a_subnet", "restricted_zone_b_subnet",
])
NUM_SUBNETS = len(SUBNET_NAMES)

# Ce zone apara fiecare paznic (blue_agent_0 ... blue_agent_4).
AGENT_ZONES = [
    ["restricted_zone_a_subnet"],
    ["operational_zone_a_subnet"],
    ["restricted_zone_b_subnet"],
    ["operational_zone_b_subnet"],
    ["admin_network_subnet", "office_network_subnet", "public_access_zone_subnet"],
]

HOST_ACTIONS = ("Analyse", "Remove", "Restore", "DeployDecoy")     # 4 note pe calculator
TRAFFIC_ACTIONS = ("AllowTrafficZone", "BlockTrafficZone")         # 2 x 9 note pe zona
GLOBAL_ACTIONS = ("Monitor", "Sleep")                              # 2 note pe paznic


def build_action_layout(agent_idx):
    """Ce inseamna fiecare din cele 242 de pozitii, in ORDINEA MEDIULUI.

    Mediul sorteaza actiunile dupa clasa Python, nu alfabetic dupa nume:
        Analyse, Monitor, Remove, Restore, Sleep, AllowTraffic, BlockTraffic, DeployDecoy,
    apoi umplutura pana la 242. Calculatoarele: server_host_0..5, user_host_0..9.
    """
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
                if subnet != zone:                  # o zona nu se blocheaza pe ea insasi
                    layout.append(("traffic", kind, z, s))
    per_host("DeployDecoy")
    layout += [("pad",)] * (ACTION_DIM - len(layout))
    return layout


ACTION_LAYOUTS = [build_action_layout(i) for i in range(NUM_AGENTS)]

# Reteaua-stea scoate notele intr-o ordine "a ei" (canonica):
#   [ 3 zone x 16 calculatoare x 4 actiuni | 3 zone x 2 tipuri x 9 subretele | 2 globale | PAD ]
_N_HOST = MAX_ZONES * HOSTS_PER_ZONE * len(HOST_ACTIONS)          # 192
_N_TRAFFIC = MAX_ZONES * len(TRAFFIC_ACTIONS) * NUM_SUBNETS        # 54
_PAD = _N_HOST + _N_TRAFFIC + len(GLOBAL_ACTIONS)                  # 248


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


# CANON_INDEX[agent, pozitie_in_mediu] = de unde iau nota din ordinea canonica
CANON_INDEX = torch.tensor([[_canonical_index(e) for e in layout] for layout in ACTION_LAYOUTS],
                           dtype=torch.long)

# ANALYSE_POS[agent, zona, calculator] = pozitia actiunii "Analyse" pe acel calculator.
# Din masca ei aflam daca un calculator exista. Zonele lipsa arata spre o pozitie de umplutura.
ANALYSE_POS = torch.full((NUM_AGENTS, MAX_ZONES, HOSTS_PER_ZONE), ACTION_DIM - 1, dtype=torch.long)
for _a, _layout in enumerate(ACTION_LAYOUTS):
    for _pos, _e in enumerate(_layout):
        if _e[0] == "host" and _e[1] == "Analyse":
            ANALYSE_POS[_a, _e[2], _e[3]] = _pos


def verify_action_layout(env):
    """Verifica pe mediul real ca harta de mai sus corespunde etichetelor actiunilor.
    Arunca eroare daca CybORG schimba ordinea (altfel agentul ar face alte actiuni decat crede)."""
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


# ---------------------------------------------------------------------------
# Mesaje intre paznici
#
# La fiecare pas, fiecare paznic trimite celorlalti 8 biti despre zonele lui:
#   bit 2z   = in zona z exista un calculator cu PROCES suspect      (z = 0, 1, 2)
#   bit 2z+1 = in zona z exista un calculator cu CONEXIUNE suspecta
#   bit 6    = sunt multe calculatoare suspecte (>= 3) -> atac in desfasurare
#   bit 7    = 1 mereu ("mesaj valid"; un mesaj gol inseamna ca nu a venit nimic)
# Paznicii 0-3 au o singura zona, deci la ei bitii 2-5 sunt mereu 0.
# Mesajele ajung la ceilalti abia la pasul urmator.
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Reteaua-stea
#
#   Pasul 1: fisa fiecarui CALCULATOR  (aceeasi retea pentru toate calculatoarele)
#   Pasul 2: fisa fiecarei ZONE        (din fisele calculatoarelor ei)
#   Pasul 3: fisa PAZNICULUI           (din fisele zonelor lui)
#   Apoi note: pe calculator (4), pe zona (18), pe paznic (2) -> 242 in ordinea mediului.
#
# O "fisa" = 64 de numere care descriu ceva; reteaua invata singura ce pune in ele.
#
# Nota despre forme: retelele lucreaza pe mai multe state-uri odata (B = cate, de ex.
# 1 cand joaca, 256 cand invata). Comentariile de forma [3 zone, 16 calc, 64] arata
# ce are UN state; B e mereu in fata si nu-l mai scriem.
# ---------------------------------------------------------------------------
CARD = 64                                              # marimea unei fise
HOST_DIM = 3                                           # proces suspect, conexiune suspecta, exista
ZONE_INFO_DIM = NUM_PHASES + 3 * NUM_SUBNETS + MSG_DIM  # faza 3 + subretea 27 + mesaje 40 = 70


def small_net(inputs, outputs, positive=True):
    """O retea mica cu 2 straturi: inputs -> CARD -> outputs.
    positive=True: iesirea trece prin ReLU (fise); False: poate fi si negativa (note)."""
    layers = [nn.Linear(inputs, CARD), nn.ReLU(), nn.Linear(CARD, outputs)]
    if positive:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def repeat_for_each_host(x):
    """[3 zone, D] -> [3 zone, 16 calc, D]: aceeasi valoare langa fiecare calculator al zonei."""
    return x.unsqueeze(-2).expand(*x.shape[:-1], HOSTS_PER_ZONE, x.shape[-1])


def repeat_for_each_zone(x):
    """[D] -> [3 zone, D]: aceeasi valoare langa fiecare zona."""
    return x.unsqueeze(-2).expand(*x.shape[:-1], MAX_ZONES, x.shape[-1])


def average_of(cards, keep, dim):
    """Media fiselor de pe dimensiunea dim, doar acolo unde keep e True."""
    keep = keep.unsqueeze(-1).float()
    return (cards * keep).sum(dim) / keep.sum(dim).clamp(min=1)


def maximum_of(cards, keep, dim):
    """Maximul fiselor de pe dimensiunea dim, doar acolo unde keep e True.
    Fisele sunt >= 0 (ReLU), deci 0 inseamna "nimic"."""
    return cards.masked_fill(~keep.unsqueeze(-1), 0.0).max(dim).values


def split_state(states, masks):
    """Sorteaza cele 223 de numere ale state-ului in "sertare".

    Intoarce:
        agent_idx   cine sunt eu (0..4)
        hosts       [3 zone, 16 calc, 3]   proces suspect?, conexiune suspecta?, exista?
        zone_info   [3 zone, 70]           faza, info subretea, mesaje
        host_exists [3 zone, 16 calc]      True daca acel calculator exista
        zone_used   [3 zone]               True daca paznicul chiar are zona aceea
    """
    B = states.shape[0]
    agent_idx = states[:, ZONES_END + MSG_DIM:].argmax(dim=-1)
    phase = F.one_hot(states[:, 0].long().clamp(0, NUM_PHASES - 1), NUM_PHASES).float()
    messages = states[:, ZONES_END:ZONES_END + MSG_DIM]

    zones = states[:, 1:ZONES_END].reshape(B, MAX_ZONES, SUBNET_BLOCK)   # 177 -> 3 zone x 59
    subnet_info = zones[:, :, 0:27]                  # care zona, ce e blocat, ce ar trebui blocat
    suspicious_process = zones[:, :, 27:43]          # 16 calculatoare
    suspicious_connection = zones[:, :, 43:59]       # 16 calculatoare

    analyse_positions = ANALYSE_POS[agent_idx].reshape(B, -1)
    host_exists = masks.gather(1, analyse_positions).reshape(B, MAX_ZONES, HOSTS_PER_ZONE)

    hosts = torch.stack([suspicious_process, suspicious_connection, host_exists.float()], dim=-1)
    zone_info = torch.cat([repeat_for_each_zone(phase),
                           subnet_info,
                           repeat_for_each_zone(messages)], dim=-1)

    is_hq = (agent_idx == HQ_AGENT_IDX).unsqueeze(1)
    zone_used = (torch.arange(MAX_ZONES) == 0) | is_hq    # zona 0 mereu; 1 si 2 doar la paznicul 4
    return agent_idx, hosts, zone_info, host_exists, zone_used


class StarTrunk(nn.Module):
    """Face fisele: calculatoare -> zone -> paznic."""

    def __init__(self):
        super().__init__()
        self.host_net = small_net(HOST_DIM + ZONE_INFO_DIM, CARD)   # calculator + info zona -> fisa
        self.zone_info_net = small_net(ZONE_INFO_DIM, CARD)         # info zona -> fisa
        self.zone_net = small_net(3 * CARD, CARD)                   # medie + maxim + info -> fisa zonei
        self.agent_net = small_net(CARD + NUM_AGENTS, CARD)         # zone + cine sunt -> fisa paznicului

    def forward(self, states, masks):
        agent_idx, hosts, zone_info, host_exists, zone_used = split_state(states, masks)

        # Pasul 1: fisa fiecarui calculator
        host_input = torch.cat([hosts, repeat_for_each_host(zone_info)], dim=-1)   # [3, 16, 73]
        host_cards = self.host_net(host_input)                                     # [3, 16, 64]

        # Pasul 2: fisa fiecarei zone
        hosts_average = average_of(host_cards, host_exists, dim=-2)                # [3, 64]
        hosts_maximum = maximum_of(host_cards, host_exists, dim=-2)                # [3, 64]
        zone_info_card = self.zone_info_net(zone_info)                             # [3, 64]
        zone_input = torch.cat([hosts_average, hosts_maximum, zone_info_card], dim=-1)  # [3, 192]
        zone_cards = self.zone_net(zone_input)                                     # [3, 64]

        # Pasul 3: fisa paznicului
        zones_average = average_of(zone_cards, zone_used, dim=-2)                  # [64]
        who_am_i = F.one_hot(agent_idx, NUM_AGENTS).float()                        # [5]
        agent_card = self.agent_net(torch.cat([zones_average, who_am_i], dim=-1))  # [64]

        return agent_idx, host_cards, zone_cards, agent_card, zone_info


class StarPolicyNet(nn.Module):
    """Actorul: din fise face o nota pentru fiecare din cele 242 de actiuni."""

    def __init__(self):
        super().__init__()
        self.trunk = StarTrunk()
        self.host_head = small_net(3 * CARD, len(HOST_ACTIONS), positive=False)          # -> 4
        self.traffic_head = small_net(2 * CARD + ZONE_INFO_DIM,
                                      len(TRAFFIC_ACTIONS) * NUM_SUBNETS, positive=False)  # -> 18
        self.global_head = small_net(CARD, len(GLOBAL_ACTIONS), positive=False)          # -> 2

    def forward(self, states, masks):
        agent_idx, host_cards, zone_cards, agent_card, zone_info = self.trunk(states, masks)

        # Intrebarea 1: ce fac cu fiecare calculator?  (Analyse, Remove, Restore, DeployDecoy)
        host_input = torch.cat([host_cards,
                                repeat_for_each_host(zone_cards),
                                repeat_for_each_host(repeat_for_each_zone(agent_card))], dim=-1)  # [3, 16, 192]
        host_scores = self.host_head(host_input)                                   # [3, 16, 4]

        # Intrebarea 2: ce legaturi blochez / deschid?  (Allow, Block catre fiecare subretea)
        traffic_input = torch.cat([zone_cards, zone_info, repeat_for_each_zone(agent_card)], dim=-1)  # [3, 198]
        traffic_scores = self.traffic_head(traffic_input)                          # [3, 18]

        # Intrebarea 3: Monitor sau Sleep?
        global_scores = self.global_head(agent_card)                               # [2]

        return to_environment_order(agent_idx, host_scores, traffic_scores, global_scores)


def to_environment_order(agent_idx, host_scores, traffic_scores, global_scores):
    """Pune toate notele intr-o lista si le rearanjeaza in ordinea celor 242 de actiuni ale mediului."""
    B = agent_idx.shape[0]
    all_scores = torch.cat([host_scores.reshape(B, -1),      # 192
                            traffic_scores.reshape(B, -1),   # 54
                            global_scores,                   # 2
                            torch.zeros(B, 1)], dim=-1)      # 1 loc pentru umplutura (mascata oricum)
    return all_scores.gather(1, CANON_INDEX[agent_idx])      # [242]


class StarValueNet(nn.Module):
    """Criticul: din fisa paznicului estimeaza cat de bine ii va merge (un numar)."""

    def __init__(self):
        super().__init__()
        self.trunk = StarTrunk()
        self.head = small_net(CARD, 1, positive=False)

    def forward(self, states, masks):
        _, _, _, agent_card, _ = self.trunk(states, masks)
        return self.head(agent_card).squeeze(-1)


def build_state(obs: np.ndarray, agent_idx: int) -> np.ndarray:
    """Observatia (210) -> state (223), cu aceeasi configuratie pentru toti paznicii:

        [faza][zona/zonele, apoi zerouri][mesaje de la paznicii 0..4][cine sunt eu]
           1            177                       5 x 8 = 40              5

    Mediul pune mesajele imediat dupa zone (deci pe pozitii diferite la paznicul 4)
    si in ordinea "ceilalti paznici", fara expeditor: slotul 0 e paznicul 1 pentru
    paznicul 0, dar paznicul 0 pentru ceilalti. Aici fiecare mesaj ajunge in slotul
    EXPEDITORULUI, deci slotul k = mereu paznicul k (slotul propriu ramane 0).
    """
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

        self.policy = StarPolicyNet()      # actorul: alege actiunea
        self.value_fn = StarValueNet()     # criticul: estimeaza cat de bine va merge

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

    def compute_gae(self, rewards, values, next_value, dones):
        values = list(values) + [next_value]
        advantages = []
        gae = 0.0

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.lam * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values[:-1])]

        return (torch.tensor(advantages, dtype=torch.float32),
                torch.tensor(returns, dtype=torch.float32))

    def update(self, batch):
        """batch: dict cu obs, masks, actions, logp_old, advantages, returns (tensori)."""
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
