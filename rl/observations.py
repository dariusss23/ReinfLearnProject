"""Legatura dintre mediul CybORG si agentul PPO din rl/agent.py (aici nu se invata nimic).

    1. Harta actiunilor si mesajele dintre paznici
    2. Memoria paznicului (HostTracker) si starea
    3. Starea impartita pe calculatoare si zone, pentru retea
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# ============================================================
# 1. Harta actiunilor si mesajele dintre paznici
# ============================================================
OBS_DIM = 210
ACTION_DIM = 242
NUM_AGENTS = 5

SUBNET_BLOCK = 59        # cate numere descriu o zona in observatie
MESSAGE_BITS = 8         # cati biti are un mesaj
HQ_AGENT_IDX = 4         # paznicul care are 3 zone (ceilalti au una)
MAX_ZONES = 3
HOSTS_PER_ZONE = 16
NUM_PHASES = 3           # fazele misiunii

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
    """Ce inseamna fiecare din cele 242 de actiuni ale unui paznic."""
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
    """Pozitia actiunii in iesirea retelei (calculatoare, apoi trafic, apoi Monitor/Sleep)."""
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
    """Verifica faptul ca harta noastra are aceeasi ordine ca mediul."""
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
    """Cele 8 biti pe care un paznic ii trimite celorlalti (ce vede in zonele lui)."""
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


# ============================================================
# 2. Memoria paznicului (HostTracker) si starea data retelei
# ============================================================
# Idee inspirata din KEEP (Cybermonic, arXiv:2509.16151); cod scris de noi.
# Observatia simpla arata o alerta doar 1-2 pasi, apoi o uita. De aceea citim si observatia
# BRUTA a CybORG, care contine rezultatul lui Analyse:
#     cmd.*       -> atacatorul are drepturi de user -> Remove ajunge (si e gratuit)
#     escalate.*  -> atacatorul are root             -> trebuie Restore (costa -1)
# si tinem minte, pentru fiecare calculator, TRACK_DIM numere.
DECAY = 0.9      # o amintire se estompeaza cu 0.9 pe pas: 1 = acum, 0 = niciodata

TRACK_NAMES = [
    "alert_since_clean",   # 1 daca a avut alerta de la ultimul Remove/Restore -> merita Analyse
    "alert_recency",       # cat de recenta e ultima alerta
    "found_user",          # Analyse a gasit cmd.*      -> Remove
    "found_root",          # Analyse a gasit escalate.* -> Restore
    "analyse_recency",     # cat de recent am facut Analyse (cat de proaspete sunt found_*)
    "clean_recency",       # cat de recent am facut Remove sau Restore
    "is_server",           # 1 = server, 0 = calculator de utilizator
]
TRACK_DIM = len(TRACK_NAMES)
TRACK_SIZE = MAX_ZONES * HOSTS_PER_ZONE * TRACK_DIM
T = {name: k for k, name in enumerate(TRACK_NAMES)}
RECENCY = [name for name in TRACK_NAMES if name.endswith("_recency")]


class HostTracker:
    """Memoria unui singur paznic, pe un singur episod.

    La fiecare pas, pentru fiecare paznic:
        tracker.observe(env, obs)        # mereu, chiar daca paznicul e ocupat
        tracker.features()               # se lipeste la finalul starii (build_state)
        tracker.record_action(action)    # dupa ce paznicul a ales o actiune
    """

    def __init__(self, env, agent_name, agent_idx):
        self.name = agent_name
        self.agent_idx = agent_idx
        self.num_zones = len(AGENT_ZONES[agent_idx])

        # numele calculatorului -> (zona, pozitie), aceeasi ordine ca in lista de actiuni
        hosts = [h for h in env.hosts(agent_name) if "router" not in h]
        self.position = {h: (k // HOSTS_PER_ZONE, k % HOSTS_PER_ZONE) for k, h in enumerate(hosts)}

        shape = (MAX_ZONES, HOSTS_PER_ZONE)
        self.flags = np.zeros(shape + (TRACK_DIM,), dtype=np.float32)
        self.steps = {name: np.full(shape, np.inf) for name in RECENCY}   # inf = niciodata
        for host, (z, h) in self.position.items():
            self.flags[z, h, T["is_server"]] = float("server" in host)

    def _alert(self, z, h):
        self.flags[z, h, T["alert_since_clean"]] = 1.0
        self.steps["alert_recency"][z, h] = 0

    def observe(self, env, obs):
        for counter in self.steps.values():
            counter += 1

        # 1) alertele din observatia simpla
        obs = np.asarray(obs)
        for z in range(self.num_zones):
            block = obs[1 + z * SUBNET_BLOCK: 1 + (z + 1) * SUBNET_BLOCK]
            alert = (block[27:27 + HOSTS_PER_ZONE] > 0) | (block[43:43 + HOSTS_PER_ZONE] > 0)
            for h in np.flatnonzero(alert):
                self._alert(z, h)

        # 2) rezultatul lui Analyse, din observatia bruta
        raw = env.env.get_observation(self.name)
        action = raw.get("action")
        if type(action).__name__ == "Analyse" and str(raw.get("success")) == "TRUE":
            host = getattr(action, "hostname", None)
            if host in self.position:
                z, h = self.position[host]
                files = [f.get("File Name", "") for f in raw.get(host, {}).get("Files", [])]
                # Analyse da o imagine proaspata: ce nu a gasit, nu mai e acolo
                self.flags[z, h, T["found_user"]] = float(any(f.startswith("cmd") for f in files))
                self.flags[z, h, T["found_root"]] = float(any(f.startswith("escalate") for f in files))
                self.steps["analyse_recency"][z, h] = 0
                if files:
                    self._alert(z, h)

    def record_action(self, action):
        entry = ACTION_LAYOUTS[self.agent_idx][int(action)]
        if entry[0] != "host":
            return
        _, kind, z, h = entry
        if kind == "Remove":                 # scoate atacatorul cu drepturi de user
            self.flags[z, h, T["alert_since_clean"]] = 0.0
            self.flags[z, h, T["found_user"]] = 0.0
            self.steps["clean_recency"][z, h] = 0
        elif kind == "Restore":              # reface calculatorul de la zero
            for name in ("alert_since_clean", "found_user", "found_root"):
                self.flags[z, h, T[name]] = 0.0
            self.steps["clean_recency"][z, h] = 0

    def shield(self, mask):
        """Interzice Restore pe calculatoarele despre care paznicul nu are niciun semn.

        Diagnostic (20 de episoade): jumatate din Restore-uri erau pe calculatoare fara alerta si
        fara rezultat Analyse; doar 16% din ele erau chiar infectate, iar fiecare Restore costa -1.
        Regula foloseste doar ce stie paznicul (memoria lui), nu starea reala.
        Pastram Restore daca: Analyse a gasit ceva SAU calculatorul a avut alerta de la ultima curatare.
        """
        mask = np.array(mask, dtype=bool)
        has_sign = (self.flags[..., T["alert_since_clean"]] > 0) \
            | (self.flags[..., T["found_user"]] > 0) \
            | (self.flags[..., T["found_root"]] > 0)

        for pos, entry in enumerate(ACTION_LAYOUTS[self.agent_idx]):
            if entry[0] == "host" and entry[1] == "Restore":
                _, _, z, h = entry
                if not has_sign[z, h]:
                    mask[pos] = False
        return mask

    def features(self):
        """Memoria ca un vector de numere, pentru retea."""
        out = self.flags.copy()
        for name, counter in self.steps.items():
            out[..., T[name]] = DECAY ** counter          # 0.9 ** inf = 0
        return out.reshape(-1)


def build_state(obs: np.ndarray, agent_idx: int, tracker: HostTracker | None = None) -> np.ndarray:
    """Starea data retelei: zonele paznicului + mesajele primite + cine sunt eu
    (+ memoria calculatoarelor, daca primim un tracker)."""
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
    if tracker is not None:
        state = np.concatenate([state, tracker.features()])
    return state


# ============================================================
# 3. Starea impartita pentru retea
# ============================================================
HOST_DIM = 3
ZONE_INFO_DIM = NUM_PHASES + 3 * NUM_SUBNETS + MSG_DIM


def split_state(states, masks, memory):
    """Imparte vectorul de stare inapoi pe calculatoare si zone."""
    B = states.shape[0]
    agent_idx = states[:, ZONES_END + MSG_DIM:STATE_DIM].argmax(dim=-1)
    phase = F.one_hot(states[:, 0].long().clamp(0, NUM_PHASES - 1), NUM_PHASES).float()
    messages = states[:, ZONES_END:ZONES_END + MSG_DIM]

    zones = states[:, 1:ZONES_END].reshape(B, MAX_ZONES, SUBNET_BLOCK)
    subnet_info = zones[:, :, 0:27]
    suspicious_process = zones[:, :, 27:43]
    suspicious_connection = zones[:, :, 43:59]

    analyse_positions = ANALYSE_POS[agent_idx].reshape(B, -1)
    host_exists = masks.gather(1, analyse_positions).reshape(B, MAX_ZONES, HOSTS_PER_ZONE)

    hosts = torch.stack([suspicious_process, suspicious_connection, host_exists.float()], dim=-1)
    if memory:                                         # memoria fiecarui calculator (HostTracker)
        remembered = states[:, STATE_DIM:STATE_DIM + TRACK_SIZE].reshape(B, MAX_ZONES, HOSTS_PER_ZONE, TRACK_DIM)
        hosts = torch.cat([hosts, remembered], dim=-1)
    zone_info = torch.cat([phase.unsqueeze(1).expand(-1, MAX_ZONES, -1),
                           subnet_info,
                           messages.unsqueeze(1).expand(-1, MAX_ZONES, -1)], dim=-1)

    is_hq = (agent_idx == HQ_AGENT_IDX).unsqueeze(1)
    zone_used = (torch.arange(MAX_ZONES) == 0) | is_hq
    return agent_idx, hosts, zone_info, host_exists, zone_used


def to_environment_order(agent_idx, host_scores, traffic_scores, global_scores):
    """Pune scorurile in ordinea actiunilor din mediu."""
    B = agent_idx.shape[0]
    all_scores = torch.cat([host_scores.reshape(B, -1),
                            traffic_scores.reshape(B, -1),
                            global_scores,
                            torch.zeros(B, 1)], dim=-1)
    return all_scores.gather(1, CANON_INDEX[agent_idx])
