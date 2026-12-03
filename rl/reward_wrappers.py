"""Reward shaping: cum transformam recompensa INAINTE ca agentul sa invete din ea.

Recompensa oficiala (BlueRewardMachine) NU se schimba. Ea ramane scorul raportat.
Aici construim doar semnalul de antrenare.

Variante (cheia "shaping" din config):
    "none"       recompensa oficiala * reward_scale
    "potential"  + potential-based shaping (Ng, Harada & Russell, 1999), COMUN:

        F = shaping_coef * (phi(starea_noua) - phi(starea_veche))
        phi(stare) = -(numarul de calculatoare compromise in TOATE zonele aparate)

        Toti agentii primesc acelasi bonus.

    "local"      + potential-based shaping PE ZONA:

        F_agent = shaping_coef * (phi_agent(starea_noua) - phi_agent(starea_veche))
        phi_agent(stare) = -(calculatoare compromise in zonele PE CARE LE APARA agentul)

        Fiecare agent primeste +1/-1 doar pentru calculatoarele lui. Asa vede legatura
        dintre Restore-ul LUI si calculatorul curatat, nu se amesteca cu ce fac altii.

    In ambele variante agentul primeste +1 imediat cand un calculator e curatat si -1
    imediat cand atacatorul intra pe unul nou, in loc sa astepte penalizarea de la Impact.
    Pe un episod, F se aduna la phi(final) - phi(start), deci nu poate fi "pacalit"
    (de exemplu, lasand atacatorul sa intre ca sa-l scoata apoi pentru bonus).

    De ce fara gamma (formula din articol e gamma*phi' - phi): cu gamma = 0.99 si
    phi negativ, agentul ar primi un mic plus la FIECARE pas, chiar daca nu face
    nimic (~ +80 pe episod in test). In plus, la noi o decizie acopera mai multi
    pasi, deci garantia exacta din articol oricum nu se aplica 1:1.
"""

from collections import Counter

# Zona contractor nu are aparator, iar atacatorul nu poate fi scos de acolo,
# deci nu o numaram: blue nu poate influenta ce se intampla in ea.
UNDEFENDED_ZONES = {"contractor_network_subnet", "internet_subnet"}


def compromised_per_zone(env):
    """Cate calculatoare (unice) are atacatorul in fiecare zona aparata: {zona: numar}.

    Informatia vine din starea interna a simulatorului. Agentul NU o vede in observatie;
    o folosim doar pentru recompensa de antrenare.
    """
    state = env.env.environment_controller.state
    hosts = set()
    for agent_name, sessions in state.sessions.items():
        if "red" not in agent_name:
            continue
        for session in sessions.values():
            if session.active:
                hosts.add(session.hostname)

    zones = Counter(state.hostname_subnet_map[h].value for h in hosts)
    for zone in UNDEFENDED_ZONES:
        zones.pop(zone, None)
    return zones


def count_compromised_hosts(env):
    """Total calculatoare compromise in zonele aparate."""
    return sum(compromised_per_zone(env).values())


class RewardShaper:
    """Se creeaza o data pe episod. reset() dupa env.reset(), shape() dupa fiecare env.step()."""

    def __init__(self, config):
        self.kind = config.get("shaping", "none")
        self.scale = config["reward_scale"]
        self.coef = config.get("shaping_coef", 1.0)
        self.prev_phi = {}          # agent -> phi la pasul anterior

    def _phi(self, env):
        """phi pentru fiecare agent blue."""
        per_zone = compromised_per_zone(env)
        agents = env.possible_agents
        if self.kind == "potential":
            total = -sum(per_zone.values())
            return {name: total for name in agents}
        if self.kind == "local":
            return {name: -sum(per_zone[z] for z in env.subnets(name)) for name in agents}
        return {}

    def reset(self, env):
        self.prev_phi = self._phi(env)

    def shape(self, env, rewards):
        """rewards: recompensele oficiale ale pasului (dict agent -> float).
        Intoarce recompensele de antrenare (dict agent -> float)."""
        shaped = {name: r * self.scale for name, r in rewards.items()}

        if self.kind in ("potential", "local"):
            phi = self._phi(env)
            for name in shaped:
                shaped[name] += self.coef * (phi[name] - self.prev_phi[name])
            self.prev_phi = phi

        return shaped
