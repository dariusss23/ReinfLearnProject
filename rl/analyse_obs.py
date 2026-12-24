"""Ce tine minte fiecare paznic despre calculatoarele lui (idee inspirata din KEEP, Cybermonic,
arXiv:2509.16151; cod scris de noi).

Problema: observatia simpla (BlueFlatWrapper) arata o alerta doar 1-2 pasi, apoi o uita.
Agentul vedea astfel ~1% din calculatoarele infectate si facea Restore aproape la intamplare.

Solutia: citim si observatia BRUTA a CybORG, care contine rezultatul lui Analyse:
    cmd.*       -> atacatorul are drepturi de user -> Remove ajunge (si e gratuit)
    escalate.*  -> atacatorul are root             -> trebuie Restore (costa -1)
si tinem minte, pentru fiecare calculator, TRACK_DIM numere (vezi TRACK_NAMES).

Folosire, la fiecare pas, pentru fiecare paznic:
    tracker.observe(env, obs)        # mereu, chiar daca paznicul e ocupat
    tracker.features()               # se lipeste la finalul starii (agent_analyse.py)
    tracker.record_action(action)    # dupa ce paznicul a ales o actiune
"""

import numpy as np

from rl.agent import ACTION_LAYOUTS, AGENT_ZONES, HOSTS_PER_ZONE, MAX_ZONES, SUBNET_BLOCK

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
    """Memoria unui singur paznic, pe un singur episod."""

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

        Diagnostic (20 de episoade, agentul analyse_local): jumatate din Restore-uri erau pe
        calculatoare fara alerta, fara rezultat Analyse si necuratate recent; doar 16% din ele
        erau chiar infectate, iar fiecare Restore costa -1. Ca masca de actiuni invalide,
        regula foloseste doar ce stie paznicul (memoria lui), nu starea reala.
        Pastram Restore daca: Analyse a gasit ceva SAU calculatorul a avut alerta de la ultima
        curatare. Interzicem si Restore pe un calculator curatat in ultimii 10 pasi fara alerta noua.
        """
        mask = np.array(mask, dtype=bool)
        f = self.features().reshape(MAX_ZONES, HOSTS_PER_ZONE, TRACK_DIM)
        for pos, entry in enumerate(ACTION_LAYOUTS[self.agent_idx]):
            if entry[0] == "host" and entry[1] == "Restore" and mask[pos]:
                host = f[entry[2], entry[3]]
                has_sign = (host[T["found_root"]] > 0 or host[T["found_user"]] > 0
                            or host[T["alert_since_clean"]] > 0)
                if not has_sign:
                    mask[pos] = False
        return mask

    def features(self):
        out = self.flags.copy()
        for name, counter in self.steps.items():
            out[..., T[name]] = DECAY ** counter          # 0.9 ** inf = 0
        return out.reshape(-1)
