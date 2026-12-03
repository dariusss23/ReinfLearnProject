"""Reward shaping: cum transformam recompensa INAINTE ca agentul sa invete din ea.

Recompensa oficiala (BlueRewardMachine) NU se schimba. Ea ramane scorul raportat.
Aici construim doar semnalul de antrenare.

Variante (cheia "shaping" din config):
    "none"       recompensa oficiala * reward_scale
    "potential"  + potential-based shaping (Ng, Harada & Russell, 1999):

        F = shaping_coef * (phi(starea_noua) - phi(starea_veche))
        phi(stare) = -(numarul de calculatoare compromise in zonele aparate)

    Agentul primeste +1 imediat cand un calculator e curatat si -1 imediat cand
    atacatorul intra pe unul nou, in loc sa astepte penalizarea de la Impact.
    Pe un episod, F se aduna la phi(final) - phi(start), deci nu poate fi "pacalit"
    (de exemplu, lasand atacatorul sa intre ca sa-l scoata apoi pentru bonus).

    De ce fara gamma (formula din articol e gamma*phi' - phi): cu gamma = 0.99 si
    phi negativ, agentul ar primi un mic plus la FIECARE pas, chiar daca nu face
    nimic (~ +80 pe episod in test). In plus, la noi o decizie acopera mai multi
    pasi, deci garantia exacta din articol oricum nu se aplica 1:1.
"""

# Zona contractor nu are aparator, iar atacatorul nu poate fi scos de acolo,
# deci nu o numaram: blue nu poate influenta ce se intampla in ea.
UNDEFENDED_ZONES = {"contractor_network_subnet", "internet_subnet"}


def count_compromised_hosts(env):
    """Cate calculatoare (unice) din zonele aparate au o sesiune activa a atacatorului.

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

    return sum(1 for h in hosts
               if state.hostname_subnet_map[h].value not in UNDEFENDED_ZONES)


class RewardShaper:
    """Se creeaza o data pe episod. reset() dupa env.reset(), shape() dupa fiecare env.step()."""

    def __init__(self, config):
        self.kind = config.get("shaping", "none")
        self.scale = config["reward_scale"]
        self.coef = config.get("shaping_coef", 1.0)
        self.prev_phi = 0.0

    def reset(self, env):
        if self.kind == "potential":
            self.prev_phi = -count_compromised_hosts(env)

    def shape(self, env, rewards):
        """rewards: recompensele oficiale ale pasului (dict agent -> float).
        Intoarce recompensele de antrenare (dict agent -> float)."""
        shaped = {name: r * self.scale for name, r in rewards.items()}

        if self.kind == "potential":
            phi = -count_compromised_hosts(env)
            bonus = self.coef * (phi - self.prev_phi)
            self.prev_phi = phi
            shaped = {name: r + bonus for name, r in shaped.items()}

        return shaped
