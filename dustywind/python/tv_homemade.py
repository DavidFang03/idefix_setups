import os

import appl
import geometry
import matplotlib.pyplot as plt
import numpy as np
from fieldlines import FieldLines
from tools import Tools

RUNS_FOLDER_PATH = str(os.getenv("RUNS_FOLDER_PATH"))

fluid = "fluidtv_b1e3"
# fluid = "fluid0_1em4_b1e3"
particles = "tv4_b1e3"
particles2 = "test3_1em4_b1e3"
project = "dustywind"

runContext = appl.Context(
    runName=fluid,
    projectPath=f"{RUNS_FOLDER_PATH}/{project}",
)
grid = runContext.grid
epsilon = float(runContext.inidata["Setup"]["epsilon"])

all_h = [5, 5.5, 6.0]
cols = len(all_h)
fig, all_axes = plt.subplots(3, cols, sharex=True, sharey="row", figsize=(10, 8))

part_ctx = appl.Context(
    runName=particles,
    projectPath=f"{RUNS_FOLDER_PATH}/{project}",
)
part2_ctx = appl.Context(
    runName=particles2,
    projectPath=f"{RUNS_FOLDER_PATH}/{project}",
)
pds = part_ctx.datatest_particles
pds2 = part2_ctx.datatest_particles
particles_nb = len(pds["x1"].data)

# Let's choose a particle
R0 = 15
all_R0 = []
all_z0 = []
uids = []

for col, h0 in enumerate(all_h):
    axs = all_axes[:, col]
    z0 = R0 * epsilon * h0

    uid = Tools(pds).find_particle_at(R0, z0, s0=1e-4, stol=5e-5)
    uids.append(uid)

    r, theta = pds["x1"].data[uid], pds["x2"].data[uid]
    vr = pds["vx1"].data[uid]
    vtheta = pds["vx2"].data[uid]
    vphi = pds["vx3"].data[uid]

    uid2 = Tools(pds2).find_particle_at(R0, z0, s0=1e-4, stol=5e-5)
    vr2 = pds["vx1"].data[uid2]
    vtheta2 = pds["vx2"].data[uid2]
    vphi2 = pds["vx3"].data[uid2]

    x, z = r * np.sin(theta), r * np.cos(theta)
    H = epsilon * x

    all_R0.append(x)
    all_z0.append(z)

    ts = pds["tstop"].data[uid]
    st = ts * x ** (-1.5)

    assert z / H > 5
    assert z / H < 7
    print(f"x={x:.1e}")
    print(f"z/H={z / H:.1e}")

    # Identify the cell
    ii = np.searchsorted(grid.X1_med, r)
    jj = np.searchsorted(grid.X2_med, theta)

    VX1, VX2, VX3, T = [], [], [], []
    for nb in range(0, min(2000, runContext.number_outputs_all), 10):
        ds1 = runContext.detector.get_dataset_gas(nb)
        print(nb)

        VX1.append(ds1["DUST0_VX1"].data[ii, jj, 0])
        VX2.append(ds1["DUST0_VX2"].data[ii, jj, 0])
        VX3.append(ds1["DUST0_VX3"].data[ii, jj, 0])

        T.append(runContext.years_all[nb])

    for i, name in enumerate([r"$v_r$", r"$v_\theta$", r"$v_\phi$"]):
        axs[i].set_ylabel(name)
    axs[0].plot(
        T, VX1, color="orange", label="Gas velocity at particle initial position"
    )

    axs[0].axhline(y=vr2, color="blue", label="Previous terminal velocity")
    axs[1].axhline(y=vtheta2, color="blue", label="Previous terminal velocity")
    l2 = axs[2].axhline(y=vphi2, color="blue", label="Previous terminal velocity")

    axs[0].axhline(y=vr, color="green", label="Terminal velocity")
    axs[1].axhline(y=vtheta, color="green", label="Terminal velocity")
    l3 = axs[2].axhline(y=vphi, color="green", label="Terminal velocity")

    axs[0].set_ylim(0, 1.5 * vr)
    axs[1].plot(
        T, VX2, color="orange", label="Gas velocity at particle initial position"
    )
    axs[1].set_ylim(1.5 * vtheta, 0)
    (l1,) = axs[2].plot(
        T, VX3, color="orange", label="Gas velocity at particle initial position"
    )
    axs[2].set_ylim(0, 1.5 * vphi)

    axs[2].set_xlabel(r"$t \quad [t_\mathrm{in}]$ ")

    for ax in axs:
        ax.grid()
        ax.set_xlim(np.min(T), np.max(T))
    axs[0].set_title(
        rf" $x={x:.0f}\,\mathrm{{au}},x={z / H:.1f}H \quad (\mathrm{{St}}={st:.2f})$"
    )
ax.legend(
    [l1, l2, l3],
    [
        "Gas velocity at particle initial position",
        "Previous terminal velocity",
        "Terminal velocity",
    ],
)
fig.suptitle(f"Terminal velocity check for {cols} different heights")
path = f"/home/dp316/dp316/dc-fang1/IdefixRuns/dustywind/python/{particles}.png"
fig.savefig(path, dpi=300)
print(path)

# gather particles position
partx = {}
partz = {}
for uid in uids:
    partx[uid] = []
    partz[uid] = []

for nb in range(part_ctx.number_outputs_all):
    pds = part_ctx.detector.get_dataset_particles(nb, geometry="spherical")
    for uid in uids:
        ii = np.where(pds["uid"].data == uid)[0][0]
        r = pds["x1"].data[ii]
        theta = pds["x2"].data[ii]

        x, z = geometry.sph_to_cart(r, theta)
        partx[uid].append(x)
        partz[uid].append(z)


def custom_streamline(ax, ds, nb, pipeline):
    fl = FieldLines(
        grid.X1_med,
        grid.X2_med,
        np.squeeze(ds["DUST0_VX1"].data),
        np.squeeze(ds["DUST0_VX2"].data),
    )

    tail = min(part_ctx.number_outputs_all, nb)
    for uid in uids:
        (lpart,) = ax.plot(partx[uid][:tail], partz[uid][:tail], color="blue")
        x0, z0 = partx[uid][0], partz[uid][0]

        X, Z = fl.solve(x0, z0)
        (lfl,) = ax.plot(X, Z, color="orange", ls="--", alpha=0.7)

    ax.legend([lpart, lfl], ["Particle trajectory", "Streamline"], loc="lower right")


# if __name__ == "__main__":
#     eps = float(runContext.inidata["Setup"]["epsilon"])
#     betamid = float(runContext.inidata["Setup"]["beta"])
#     densityFloor = float(runContext.inidata["Setup"]["densityFloor"])

#     quantities = [
#         appl.MapMovie2D(
#             "DUST0_RHO",
#             r"$\rho$",
#             title="Dust density",
#             plot_coords=[0, 0],
#             streamlines=["DUST0_VX1", "DUST0_VX2"],
#             style_kwargs={"cmap": "inferno"},
#             customize=custom_streamline,
#             ymin=0,
#             ymax=50,
#             norm="log",
#         ),
#     ]

#     fig1 = appl.Fig(quantities)

#     # Initialize context
#     # Inject ONLY the 2D fields into the pipeline
#     pipeline = appl.Pipeline(
#         runContext,
#         [fig1],
#     )
#     pipeline.run()
