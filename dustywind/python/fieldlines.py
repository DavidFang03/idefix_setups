import geometry
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator


def escape_r(s, pos):
    r = geometry.cart_to_sph(*pos)[0]
    rmax = 100

    return r - rmax


def escape_z(s, pos):
    x, z = pos
    epsilon = 0.05
    hmin = 3.0
    zmin = x * hmin * epsilon

    return z - zmin


escape_r.terminal = True
escape_r.direction = 1
escape_z.terminal = True
escape_z.direction = -1


class FieldLines:
    def __init__(self, r, theta, ur, utheta):

        self.ur_i, self.utheta_i = (
            RegularGridInterpolator(
                (r, theta),
                ur,
                bounds_error=False,
                fill_value=None,
            ),
            RegularGridInterpolator(
                (r, theta),
                utheta,
                bounds_error=False,
                fill_value=None,
            ),
        )

    def f(self, s, pos):
        # dpos/ds = f(pos,s) = u(pos(s))
        x, z = pos
        r, theta = geometry.cart_to_sph(x, z)
        assert theta > 0

        ur, utheta = self.ur_i([r, theta]).item(), self.utheta_i([r, theta]).item()
        ux = geometry.ux_fromspherical(theta, ur, utheta)
        uz = geometry.uz_fromspherical(theta, ur, utheta)

        return ux, uz

    def solve(self, x0, z0):
        sol = solve_ivp(
            self.f, t_span=[0, 1e6], events=[escape_r, escape_z], y0=[x0, z0]
        )
        return sol.y
