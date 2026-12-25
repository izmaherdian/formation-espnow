from .p import P


class PV(P):
    """v = v_leader(taksiran) + kp * e. Kontroler tesis ditambah satu suku: kecepatan leader."""
    params = ("kp",)

    def command(self, obs):
        return obs.leader.velocity + super().command(obs)
