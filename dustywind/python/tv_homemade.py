import os
import appl
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

runName = "fluidtv_b1e3"
RUNS_FOLDER_PATH = str(os.getenv("RUNS_FOLDER_PATH"))

project = "dustywind"

runContext = appl.Context(
    runName=runName,
    projectPath=f"{RUNS_FOLDER_PATH}/{project}",
)
grid = runContext.grid

epsilon = float(runContext.inidata["Setup"]["epsilon"])
num_r = int(runContext.inidata["Particles"]["num_r"])
num_theta = int(runContext.inidata["Particles"]["num_theta"])
num_size = int(runContext.inidata["Particles"]["num_size"])

uids_grid = np.arange(num_r * num_theta * num_size).reshape(num_r, num_theta, num_size)

same_r = uids_grid[0, :, :].flatten()
same_angle = uids_grid[:, 0, :].flatten()
same_size = uids_grid[:, :, 4:].flatten()

same_pos = [uid for uid in same_r if uid in same_angle]
uids = same_pos


VX1, VX2, VX3, T = [], [], [], []
fig, axs = plt.subplots(3, sharex=True)

ds = runContext.datatest_particles

# Let's find a particle that is a convenient position:
# r = 10, z = 5H ?
R0 = 10
z0 = 5 * epsilon * R0

Found = False
for uid in range(int(1e6)):
    r, theta = (
        ds["x1"].data[uid],
        ds["x2"].data[uid],
    )
    z = r * np.cos(theta)
    x = r * np.sin(theta)
    if abs(x - R0) < 1e-1 and abs(z - 1.05 * z0) < 5e-2:
        print("found")
        Found = True
        break

if Found == False:
    raise ValueError

uids = [uid]

vr = ds["vx1"].data[uids]
vtheta = ds["vx2"].data[uids]
vphi = ds["vx3"].data[uids]


print(vr)
print(f"r={r}, theta={theta}")

H = epsilon * x
print(f"cyl radius is {x}")
print(f"altitude is {z / H}")

ii = np.searchsorted(grid.X1_med, r)
jj = np.searchsorted(grid.X2_med, theta)


for nb in range(runContext.number_outputs_all):
    ds1 = runContext.detector.get_dataset_gas(nb)

    VX1.append(ds1["DUST0_VX1"].data[ii, jj, 0])
    VX2.append(ds1["DUST0_VX2"].data[ii, jj, 0])
    VX3.append(ds1["DUST0_VX3"].data[ii, jj, 0])

    # print(VX1)
    T.append(runContext.years_all[nb])

axs[0].plot(T, VX1)
axs[0].axhline(y=vr)
axs[1].plot(T, VX2)
axs[1].axhline(y=vtheta)
axs[2].plot(T, VX3)
axs[2].axhline(y=vphi)

for ax in axs:
    ax.grid()
# for ax in axs:
# ax.set_ylim(0, None)
path = f"/home/dp316/dp316/dc-fang1/IdefixRuns/dustywind/python/{runName}.png"
fig.savefig(path)
print(path)
