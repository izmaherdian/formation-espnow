"""Menjalankan kode JKSU asli (vendor/jksu, tidak diubah) untuk satu drone."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vendor" / "jksu"))
import agent.quad_dynamics as dyn  # noqa: E402
from agent.quad_control import QuadControl  # noqa: E402
from scipy.integrate import ode as scipy_ode  # noqa: E402


class RK4:
    """Pengganti scipy ode dengan antarmuka yang sama."""
    def __init__(self, f): self.f = f
    def set_integrator(self, *a, **k): return self
    def set_initial_value(self, y, t): self.y = np.array(y, float); return self
    def set_f_params(self, *a): self.p = a

    def integrate(self, t, tn):
        h, f, y, p = tn - t, self.f, self.y, self.p
        k1 = f(t, y, *p); k2 = f(t + h/2, y + h/2*k1, *p); k3 = f(t + h/2, y + h/2*k2, *p); k4 = f(tn, y + h*k3, *p)
        self.y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
        return self.y


class Dopri5:
    """Integrator kode asli (dopri5) dengan tipe angka yang benar dan toleransi ketat."""
    def __init__(self, f): self.o = scipy_ode(f)
    def set_integrator(self, *a, **k): self.o.set_integrator("dopri5", atol=1e-10, rtol=1e-10, nsteps=5000); return self
    def set_initial_value(self, y, t): self.o.set_initial_value(y, t); return self
    def set_f_params(self, *a): self.o.set_f_params(*a)
    def integrate(self, t, tn): return self.o.integrate(tn).copy()


class JksuWind:
    def __init__(self, magnitude, elevation): self.magnitude, self.elevation = magnitude, elevation
    def evaluate_wind(self, t): return float(self.magnitude(t)), np.pi, self.elevation


class _Traj:
    def __init__(self, ctrl): self.ctrlType, self.sDes = ctrl, np.zeros(19)


def simulate(position, setpoint, wind, steps, dt=0.005, integral=True, integrator=RK4, ctrl="xy_vel_z_pos"):
    """setpoint(t) -> (posisi(3), kecepatan(3)). Mengembalikan state tiap langkah (steps, 21)."""
    dyn.ode = integrator
    quad = dyn.QuadDynamics(0, custom_pos=position)
    quad.params["useIntergral"] = integral
    control = QuadControl(quad, 3)
    control.yaw_w = 1.5 / 8.0
    traj, out = _Traj(ctrl), []
    for k in range(steps):
        t = k * dt
        traj.sDes[0:3], traj.sDes[3:6] = setpoint(t)
        control.controller(traj, quad, None, dt)
        quad.update(t, dt, control.w_cmd, wind)
        out.append(np.array(quad.state))
    return np.array(out)
