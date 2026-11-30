import numpy as np


class Tools:
    def __init__(self, ds):
        self.ds = ds

    def find_particle_at(self, R0, z0):
        ds = self.ds
        for uid in range(int(1e6)):
            r, theta = (
                ds["x1"].data[uid],
                ds["x2"].data[uid],
            )
            z = r * np.cos(theta)
            x = r * np.sin(theta)
            if abs(x - R0) < 1e-1 and abs(z - 1.05 * z0) < 5e-2:
                print("found")
                return uid

        raise ValueError
