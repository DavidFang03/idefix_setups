import numpy as np


def ux_fromspherical(theta, ur, utheta):
    ux = np.sin(theta) * np.squeeze(ur) + np.cos(theta) * np.squeeze(utheta)
    return ux


def uz_fromspherical(theta, ur, utheta):
    uz = np.cos(theta) * np.squeeze(ur) - np.sin(theta) * np.squeeze(utheta)
    return uz


def cart_to_sph(x, z):
    r, theta = np.hypot(x, z), np.pi / 2 - np.atan2(z, x)
    return r, theta


def sph_to_cart(r, theta):
    x, z = r * np.sin(theta), r * np.cos(theta)
    return x, z
