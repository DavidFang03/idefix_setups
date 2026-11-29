import os

import appl
import common
import matplotlib
import numpy as np

RUNS_FOLDER_PATH = str(os.getenv("RUNS_FOLDER_PATH"))

project = "cleanwind"
runName = "mr_relax2_b1e3"

runContext = appl.Context(
    runName=runName,
    projectPath=f"{RUNS_FOLDER_PATH}/{project}",
    code="idefix",
    custom_name="ft",
)

epsilon = runContext.inidata["Setup"]["epsilon"]
grid = runContext.grid
r = grid.X1_med
theta = grid.X2_med


def vpsi(ax, ds, on, fn):

    x = 5.0

    zmax = 3.0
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
    ax.set_xlim(-zmax / H, zmax / H)

    ax.set_ylabel(r"$v_\psi$")
    ax.set_xlabel(r"$z/H$")

    leg1 = ax.legend(handles=[l1, l2, l3, l4, l5, l6], loc="upper left")
    ax.add_artist(leg1)
    ax.legend(handles=[l7, l8, l9], loc="upper right")
    ax.grid()


def vpsi_zoom(ax, ds, on, fn):

    x = 5.0

    zmax = 0.5
    Z = np.linspace(-zmax, zmax, 200)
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

    ax.set_ylim(-0.2e-3, 0.4e-3)

    ax.set_xlim(-zmax / H, zmax / H)

    ax.set_ylabel(r"$v_\psi$")
    ax.set_xlabel(r"$z/H$")

    leg1 = ax.legend(handles=[l1, l2, l3, l4, l5, l6], loc="upper left")
    ax.add_artist(leg1)
    ax.legend(handles=[l7, l8, l9], loc="upper right")
    ax.grid()

    formatter = matplotlib.ticker.ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(formatter)


x = 5.0


quantities = [
    appl.CustomQuantity(
        "vB",
        r"$v_\psi$",
        title=f"Flux transport terms at $R={x}$ au",
        plot_coords=[0, 0],
        customize=vpsi,
        xlabel="$z/H$",
    ),
    # appl.CustomQuantity(
    #     "vBzoom",
    #     r"$v_\psi$",
    #     title=f"Flux transport terms at $R={x}$ au",
    #     plot_coords=[0, 1],
    #     customize=vpsi_zoom,
    #     xlabel="$z/H$",
    # ),
]

fig1 = appl.Fig(quantities)

if __name__ == "__main__":
    pipeline = appl.Pipeline(runContext, [fig1])

    pipeline.run()
