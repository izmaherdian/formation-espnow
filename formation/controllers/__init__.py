"""Kontroler outer loop follower: bagian yang dibandingkan."""
from .apf import APF
from .base import Controller
from .lqr import LQR
from .p import P
from .pid import PID
from .pv import PV
from .smc import SMC

CONTROLLERS = {"P_tesis": P, "P": P, "PV": PV, "PID": PID, "LQR": LQR, "APF": APF, "SMC": SMC}
LABELS = {"P_tesis": "P (tesis)", "P": "P (ditala)", "PV": "P + v leader", "PID": "PID", "LQR": "LQR", "APF": "APF", "SMC": "SMC"}
