"""Dari mana keunggulan LQR berasal? P + kecepatan leader taksiran, tanpa suku LQR lainnya.

Dua gain P: hasil penalaan dan gain tesis. Diuji tanpa dan dengan waktu tunda respons drone 0.37 s.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from formation import controllers  # noqa: E402
from formation.config import load  # noqa: E402
from formation.controllers.lqr import lqr_gain  # noqa: E402
from formation.metrics import evaluate  # noqa: E402
from formation.simulator import run  # noqa: E402


class PFeedforward(controllers.P):
    def command(self, obs):
        return obs.leader.velocity + super().command(obs)


if __name__ == "__main__":
    cfg, out = load(), {}
    controllers.CONTROLLERS["P_ff"] = PFeedforward
    cfg["controllers"]["P_ff"] = cfg["controllers"]["P"]
    controllers.CONTROLLERS["P_tesis_ff"] = PFeedforward
    cfg["controllers"]["P_tesis_ff"] = cfg["controllers"]["P_tesis"]
    slow = copy.deepcopy(cfg)
    slow["base"]["plant"]["extra_dead_time"] = 0.37
    nom = cfg["scenarios"]["nominal"]
    conds = {"nominal": nom, "latency500": {**nom, "latency_ms": 500.0}}
    flat = [c for c in conds.values() for _ in range(10)]
    for name in ("P", "P_ff", "LQR", "P_tesis", "P_tesis_ff"):
        out[name] = {}
        for tag, c_ in (("", cfg), ("_slow", slow)):
            m = evaluate(run(c_, "straight", flat, list(range(10)) * 2, name), cfg["base"])
            for i, c in enumerate(conds):
                out[name][c + tag] = float(m["rmse"][10 * i:10 * i + 10].mean())
                out[name][c + tag + "_final"] = float(m["final_error"][10 * i:10 * i + 10].mean())
    g = cfg["controllers"]["LQR"]
    out["K"] = [float(k) for k in lqr_gain(g["model_T"], (g["q_e"], g["q_v"], g["q_i"]))]
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "ablation.json").write_text(json.dumps(out, indent=1))
