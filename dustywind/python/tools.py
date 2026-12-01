import numpy as np


class Tools:
    def __init__(self, ds):
        self.ds = ds

    def find_particle_at(self, R0, z0, rtol=1e-1, ztol=5e-2):
        ds = self.ds
        particles_nb = len(ds["x1"].data)

        for uid in range(particles_nb):
            r, theta = (
                ds["x1"].data[uid],
                ds["x2"].data[uid],
            )
            z = r * np.cos(theta)
            x = r * np.sin(theta)
            if abs(x - R0) < rtol and abs(z - z0) < ztol:
                print("found")
                return uid

        raise ValueError
