import os

import appl
import numpy as np
from fieldlines import FieldLines
from tools import Tools

RUNS_FOLDER_PATH = str(os.getenv("RUNS_FOLDER_PATH"))

project = "dustywind"
runName = "test2_fluid_b1e3"

runContext = appl.Context(
    runName=runName,
    projectPath=f"{RUNS_FOLDER_PATH}/{project}",
)

grid = runContext.grid
epsilon = float(runContext.inidata["Setup"]["epsilon"])

num_r = int(runContext.inidata["Particles"]["num_r"])
num_theta = int(runContext.inidata["Particles"]["num_theta"])
num_size = int(runContext.inidata["Particles"]["num_size"])

# uids_grid = np.arange(num_r * num_theta * num_size).reshape(num_r, num_theta, num_size)

# same_r = uids_grid[0, :, :].flatten()
# same_angle = uids_grid[:, 0, :].flatten()
# same_size = uids_grid[:, :, 4:].flatten()

# same_pos = [uid for uid in same_r if uid in same_angle]
# uids = same_pos

R0 = 10
z0 = 5 * epsilon * R0
# uid = Tools(runContext.datatest_particles).find_particle_at(R0, z0)
# uids = [uid]
uid = 100
uids = [uid]

r, theta = (
    runContext.datatest_particles["x1"].data[uid],
    runContext.datatest_particles["x2"].data[uid],
)
R0 = r * np.sin(theta)
z0 = r * np.cos(theta)

# def inspect_particle_initialvelocity(ax, ds1, nb, pipeline):

#     # ds = pipeline.context.datatest_particles
#     ds = ds1
#     dilute = 1
#     uids = np.arange(len(ds["x1"].data))[::dilute]

#     r, theta, sizes = ds["x1"].data[uids], ds["x2"].data[uids], (size(ds) * 1e6)[uids]
#     x, y = r * np.sin(theta), r * np.cos(theta)

#     sc = ax.scatter(x, y, c=colors(ds1)[uids], s=1e-2 * dilute, alpha=0.9)
#     # fig = ax.get_figure()
#     # fig.colorbar(sc, label="size (um)")

#     ax.set_aspect("equal")
#     # ax.set_xlim(runContext.grid.xmin, runContext.grid.xmax)
#     # ax.set_ylim(runContext.grid.ymin, runContext.grid.ymax)


VX1 = []
T = []


def custom_streamline(ax, ds, nb, pipeline):
    fl = FieldLines(
        grid.X1_med,
        grid.X2_med,
        np.squeeze(ds["DUST0_VX1"].data),
        np.squeeze(ds["DUST0_VX2"].data),
    )

    X, Z = fl.solve(R0, z0)
    ax.plot(X, Z, label="Streamline", ls="--", alpha=0.7)
    ax.legend(loc="lower right")


def inspect_particle_initialvelocity(ax, ds1, nb, pipeline):

    ds = pipeline.context.datatest_particles
    # ds = ds1
    dilute = 1
    # uids = np.arange(len(ds["x1"].data))[::dilute]
    uids = [0]

    vr = ds["vx1"].data[uids]
    vtheta = ds["vx2"].data[uids]
    vphi = ds["vx3"].data[uids]
    r, theta, sizes = ds["x1"].data[uids], ds["x2"].data[uids], (size(ds) * 1e6)[uids]

    # ax.axhline(y=vr)

    ii = np.searchsorted(grid.X1_med, r)
    jj = np.searchsorted(grid.X2_med, theta)
    print(ii, jj)

    VX1.append(float(ds1["VX1"].data[ii, jj, 0]))
    print(VX1)
    T.append(runContext.years_all[nb])

    ax.plot(T, VX1)
    ax.set_xlim(0, runContext.years_all[-1])
    # fig = ax.get_figure()
    # fig.colorbar(sc, label="size (um)")

    # ax.set_xlim(runContext.grid.xmin, runContext.grid.xmax)
    # ax.set_ylim(runContext.grid.ymin, runContext.grid.ymax)


def dvphi(ds):
    vphig = np.squeeze(ds["VX3"].data)
    vphid = np.squeeze(ds["DUST0_VX3"].data)

    return (vphid - vphig) / vphid


if __name__ == "__main__":
    # uids = list(uids_grid.flatten()[::10])
    # same_pos = [uid for uid in same_r if uid in same_angle and uid in same_size]
    # uids = list(same_r)
    # uids = [list(same_pos)[0]]
    # uids = list(same_size)
    # uids = "all"

    eps = float(runContext.inidata["Setup"]["epsilon"])
    betamid = float(runContext.inidata["Setup"]["beta"])
    densityFloor = float(runContext.inidata["Setup"]["densityFloor"])

    # def title(ax, v, nb):
    #     fig = ax.get_figure()
    #     fig.suptitle(rf"$t={float_to_latex(runContext.times_all[nb] / (2 * np.pi))}$ yr")

    # def totaddmass(v):
    #     dr, dtheta = np.meshgrid(np.diff(v.rl), np.diff(v.thetal))
    #     return np.sum(v.data["addedMass"] * Rgrid * dr * dtheta)

    quantities = [
        appl.MapMovie2D(
            "DUST0_RHO",
            r"$\rho$",
            title="Dust density",
            plot_coords=[0, 0],
            streamlines=["DUST0_VX1", "DUST0_VX2"],
            style_kwargs={"cmap": "inferno"},
            customize=custom_streamline,
            ymin=0,
            ymax=50,
            norm="log",
            uids=uids,
            # parts_color=colors,
        ),
        appl.MapMovie2D(
            "deltavphi",
            r"$dvphi$",
            title="Deltavphi/vphi",
            plot_coords=[0, 1],
            # streamlines=["DUST0_VX1", "DUST0_VX2"],
            style_kwargs={"cmap": "coolwarm"},
            compute=dvphi,
            ymin=0,
            ymax=50,
            bounds=[-1e-1, 1e-1],
            # norm="log",
            # uids=uids,
            # parts_color=colors,
        ),
        # appl.CustomQuantity(
        #     "scatter",
        #     # r"$Size distribution$",
        #     title="vr",
        #     plot_coords=[0, 1],
        #     customize=inspect_particle_initialvelocity,
        #     # ymin=0,
        #     # ymax=20,
        #     # xmin=0,
        #     # xmax=40,
        #     # xmin=0,
        #     # xmax=100,
        #     # ymin=0,
        #     # ymax=50,
        # ),
    ]

    # for qty in quantities:
    #     qty.uids = uids
    #     qty.parts_color = colors
    fig1 = appl.Fig(quantities)
    # fig1.axes[0, 0].xmin = 0

    custom_fields2D = []

    # Initialize context
    # Inject ONLY the 2D fields into the pipeline
    pipeline = appl.Pipeline(
        runContext,
        [fig1],
    )
    pipeline.run()
