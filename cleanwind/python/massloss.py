import appl
import common
import matplotlib.pyplot as plt
import numpy as np
from common import WindyDisk, float_to_latex, plasmabeta

discrete_cmap = plt.get_cmap("turbo_r").resampled(40)

projectPath = "/home/dp316/dp316/dc-fang1/IdefixRuns/cleanwind"
task = "mr_relax2_b1e3"


runContext = appl.Context(
    task,
    projectPath,
    custom_name="vB",
)


beta0 = float(runContext.inidata["Setup"]["beta"])
epsilon = float(runContext.inidata["Setup"]["epsilon"])
betamid = float(runContext.inidata["Setup"]["beta"])
densityFloor = float(runContext.inidata["Setup"]["densityFloor"])

x = 10
z = 4 * epsilon * x
z = 0

zoom = True

wd = WindyDisk(runContext.inidata, runContext.grid, z=z)
grid = runContext.grid

RLine = runContext.grid.X1


def title(ax, v, nb):
    fig = ax.get_figure()
    fig.suptitle(rf"$t={float_to_latex(runContext.times_all[nb] / (2 * np.pi))}$ yr")


# def totaddmass(v):
#     dr, dtheta = np.meshgrid(np.diff(v.rl), np.diff(v.thetal))
#     return np.sum(v.data["addedMass"] * Rgrid * dr * dtheta)


def vpsi(ax, ds, on, fn):

    zmax = 3.0
    if zoom:
        zmax = 0.5
    Z = np.linspace(-zmax, zmax, 500)
    ft = common.FluxTransport(grid, ds).at(x, Z)

    H = x * epsilon

    (l1,) = ax.plot(
        Z / H, ft.advection_term, label="Advection" + ft.formulas["Advection"]
    )
    (l2,) = ax.plot(Z / H, ft.ohmic_term, label="Ohm: " + ft.formulas["Ohm"])
    (l3,) = ax.plot(
        Z / H, ft.ambipolar_term_1, label="Ambipolar 1: " + ft.formulas["Ambipolar 1"]
    )
    (l4,) = ax.plot(
        Z / H, ft.ambipolar_term_2, label="Ambipolar 2: " + ft.formulas["Ambipolar 2"]
    )
    (l5,) = ax.plot(
        Z / H, ft.ambipolar_term_3, label="Ambipolar 3: " + ft.formulas["Ambipolar 3"]
    )
    (l6,) = ax.plot(
        Z / H, ft.ambipolar_term_4, label="Ambipolar 4: " + ft.formulas["Ambipolar 4"]
    )

    (l7,) = ax.plot(
        Z / H, ft.gressel, label="Gressel 2020: 3 first terms", color="red", ls="--"
    )
    (l8,) = ax.plot(Z / H, ft.total, label="Sum (all 6 terms)", color="black", ls="--")
    (l9,) = ax.plot(
        Z / H,
        ft.from_idefix,
        label="Using idefix EX3 output directly:" + ft.formulas["idefix"],
        color="blue",
        ls="--",
    )

    ax.set_ylim(-0.02, 0.04)
    if zoom:
        ax.set_ylim(-0.2e-3, 0.4e-3)

    ax.set_xlim(-zmax / H, zmax / H)

    ax.set_ylabel(r"$v_\psi$")
    ax.set_xlabel(r"$z/H$")

    leg1 = ax.legend(handles=[l1, l2, l3, l4, l5, l6], loc="upper left")
    ax.add_artist(leg1)
    ax.legend(handles=[l7, l8, l9], loc="upper right")
    ax.grid()


inferno = {"cmap": "inferno"}
quantities = [
    appl.MapMovie2D(
        "RHO",
        r"\rho",
        title="Gas density",
        plot_coords=[0, 0],
        streamlines=["VX1", "VX2"],
        customize=title,
        bounds=[densityFloor, 1],
        # xmax=10,
        # ymin=-10,
        # ymax=10,
    ),
    appl.MapMovie2D(
        "beta",
        r"$\beta$",
        title=r"Plasma $\beta$ (poloidal)",
        plot_coords=[0, 1],
        streamlines=["BX1", "BX2"],
        compute=plasmabeta,
        bounds=[1, betamid],
        norm="log",
        contours=[1],
    ),
    # appl.MapMovie2D(
    #     "addedMass",
    #     r"$m_+$",
    #     title=r"Added mass",
    #     plot_coords=[2, 0],
    #     norm="log",
    # ),
    # OneComponentOneVariable(
    #     "TotalAddedMass",
    #     r"$M_+$",
    #     plot_coords=[2, 1],
    #     compute=totaddmass,
    #     yscale="log",
    # ),
    # OneComponentOneVariable(
    #     "totalmass",
    #     r"$M_\mathrm{disk}$",
    #     plot_coords=[2, 2],
    #     compute=wd.totalmass,
    #     yscale="log",
    # ),
    # OneComponentOneVariable(
    #     "Macc",
    #     r"$\dot M_\mathrm{acc}$",
    #     plot_coords=[1, 0],
    #     compute=wd.Macc,
    #     # yscale="log",
    #     ymin=-3e-4,
    #     ymax=3e-4,
    # ),
    appl.LineMovie1D(
        "zetap",
        r"$\zeta_+$",
        plot_coords=[0, 2],
        compute=wd.massloss_up,
        customize=grid,
        xlabel="$R$",
        yscale="log",
    ),
    appl.LineMovie1D(
        "Ephi0",
        r"$E_\phi(R, \pi/2)$",
        plot_coords=[1, 2],
        compute=wd.Ephi_midplane,
        xlabel="$R$",
    ),
    appl.LineMovie1D(
        "vB",
        r"$v_B$",
        plot_coords=[1, 3],
        compute=wd.vB,
        xlabel="$R$",
    ),
    appl.LineMovie1D(
        "Bz0",
        r"$B_z(R,\pi/2)$",
        plot_coords=[0, 3],
        compute=wd.bz_midplane,
        xlabel="$R$",
        yscale="log",
    ),
    appl.LineMovie1D(
        "mid_beta",
        r"$\beta_\mathrm{mid}$",
        plot_coords=[2, 3],
        compute=wd.midplane_beta,
        customize=grid,
        xlabel="$R$",
        yscale="log",
    ),
    appl.SpaceTimeHeatmap(
        "Psimid",
        r"$\Psi_\mathrm{mid}(R,t)$",
        plot_coords=[1, 1],
        compute=wd.flux_function,
        # xqty=wd.RLine,
        rotate=True,
        # compute=wd.flux_function,
        # bounds=[0, 0.005],
        style_kwargs={"cmap": discrete_cmap},
        # xmax=10,
    ),
]

quantities = [
    # appl.MapMovie2D(
    #     "BX1",
    #     plot_coords=[1, 1],
    #     bounds=[-1e-4, 1e-4],
    #     xmax=20,
    #     ymin=-20,
    #     ymax=20,
    # ),
    # appl.MapMovie2D(
    #     "BX2",
    #     plot_coords=[1, 2],
    #     bounds=[-1e-4, 1e-4],
    #     xmax=20,
    #     ymin=-20,
    #     ymax=20,
    # ),
    # appl.MapMovie2D(
    #     "BX3",
    #     plot_coords=[1, 3],
    #     bounds=[-1e-4, 1e-4],
    #     xmax=20,
    #     ymin=-20,
    #     ymax=20,
    # ),
    # appl.MapMovie2D(
    #     "RHO",
    #     r"$\rho$",
    #     title="Gas density",
    #     plot_coords=[0, 0],
    #     streamlines=["VX1", "VX2"],
    #     customize=title,
    #     bounds=[densityFloor, 1e-4],
    #     style_kwargs={"cmap": "inferno"},
    #     norm="log",
    #     # xmax=10,
    #     # ymin=-10,
    #     # ymax=10,
    # ),
    # appl.MapMovie2D(
    #     "beta",
    #     r"$\beta$",
    #     title=r"Plasma $\beta$ (poloidal)",
    #     plot_coords=[0, 1],
    #     streamlines=["BX1", "BX2"],
    #     compute=plasmabeta,
    #     bounds=[1, betamid],
    #     norm="log",
    #     contours=[1],
    # ),
    # appl.LineMovie1D(
    #     "zetap",
    #     r"$\zeta_+$",
    #     title="Wind mass loss (up)",
    #     plot_coords=[0, 2],
    #     compute=wd.massloss_up,
    #     customize=grid,
    #     xlabel="$R$",
    #     yscale="log",
    #     ymin=1e-7,
    #     ymax=1e-4,
    # ),
    appl.SpaceTimeHeatmap(
        "Psimid",
        r"$\Psi_\mathrm{mid}(R,t)$",
        title=f"Magnetic flux at $z= {wd.z / (epsilon * x):.1f}H(R={x} au)$",
        plot_coords=[0, 0],
        compute=wd.flux_function,
        # xqty=wd.RLine,
        xmin=5,
        xmax=15,
        # norm="log",
        rotate=True,
        bounds=[5e-4, 2e-2],
        style_kwargs={"cmap": discrete_cmap},
        # yscale="log",
        # xmax=10,
    ),
    # appl.LineMovie1D(
    #     "vB",
    #     r"$v_B$",
    #     plot_coords=[1, 0],
    #     compute=wd.vB,
    #     xlabel="$R$",
    #     ymin=-0.001,
    #     ymax=0.003,
    # ),
    appl.CustomQuantity(
        "vB",
        r"$v_\psi$",
        title=f"Flux transport terms at $R={10}$ au",
        plot_coords=[0, 1],
        customize=vpsi,
        xlabel="$z/H$",
    ),
    # appl.LineMovie1D(
    #     "Bz0",
    #     r"$B_z(R,\pi/2)$",
    #     title="Midplane $B_z$",
    #     plot_coords=[0, 3],
    #     compute=wd.bz_midplane,
    #     xlabel="$R$",
    #     yscale="log",
    #     ymin=1e-6,
    #     ymax=1e-3,
    # ),
]

fig1 = appl.Fig(quantities)

if __name__ == "__main__":
    pipeline = appl.Pipeline(runContext, [fig1])

    pipeline.run()
