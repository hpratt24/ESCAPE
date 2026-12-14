import zarr
import numpy as np
import xarray as xr
import os
from pathlib import Path
from freeqdsk import geqdsk
from scipy.interpolate import RegularGridInterpolator

# ----------------- USER SPECIFY -----------------

# Shot Parameters
SHOT = 30421
TIME = 0.35

# Nominal height of the upgraded MAST Nd:YAG Thomson measurement plane [m]
# https://scientific-publications.ukaea.uk/wp-content/uploads/Published/RSIVOL81p10d520.pdf
THOMSON_Z = 0 # 0.0145

# Output directory
OUTPUT_DIR = f"examples/device_prediction/MAST/inputs/shots/{SHOT}_{TIME}s" # None for no input directory
if OUTPUT_DIR is not None:
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ----------------- HELPER FUNCTIONS --------------

def access_shot(shot):
    # Open the Level 2 shot data
    endpoint_url = 'https://s3.echo.stfc.ac.uk'
    url = f's3://mast/level2/shots/{shot}.zarr'

    # Get a handle to the remote file
    store = zarr.storage.FsspecStore.from_url(
        url,
        storage_options=dict(
            protocol='simplecache',
            target_protocol="s3",
            cache_storage='.cache',
            target_options=dict(
                anon=True, endpoint_url=endpoint_url, asynchronous=True
            )
        )
    )

    return store

# ----------------- CORE FUNCTIONS -----------------

def build_equilibrium(shot, time):

    # Helper Functions

    def get_time_value(variable, eq):
        """Extract a scalar equilibrium quantity at selected time."""
        return float(
            eq[variable].isel(time=time_idx).values
        )

    def get_profile(variable, eq):
        """Extract a 1D equilibrium profile at selected time."""
        return np.asarray(
            eq[variable].isel(time=time_idx).values,
            dtype=float
        )

    store = access_shot(shot)

    # Load MAST wall geometry
    wall = xr.open_zarr(store, group="wall")

    # Extract limiter coordinates
    limiter_r = np.asarray(wall["limiter_r"].values, dtype=float)
    limiter_z = np.asarray(wall["limiter_z"].values, dtype=float)

    # Remove invalid coordinates, if present
    valid = np.isfinite(limiter_r) & np.isfinite(limiter_z)

    limiter_r = limiter_r[valid]
    limiter_z = limiter_z[valid]

    # Conversion to g-file

    eq = xr.open_zarr(store, group='equilibrium')

    times = eq["time"].values
    time_idx = int(np.argmin(np.abs(times - time)))
    actual_time = float(times[time_idx])

    R = np.asarray(eq["major_radius"].values, dtype=float)
    Z = np.asarray(eq["z"].values, dtype=float)

    nx = len(R)
    ny = len(Z)

    rdim = R[-1] - R[0]
    zdim = Z[-1] - Z[0]

    rleft = R[0]
    zmid = 0.5 * (Z[0] + Z[-1])

    # FreeQDSK expects the 2D flux array in (R, Z) order.
    # FAIR-MAST stores it in (Z, R) order.
    psi_zr = np.asarray(
        eq["psi"].isel(time=time_idx).values,
        dtype=float
    )

    psi_grid = psi_zr.T.copy()

    rmagx = get_time_value("magnetic_axis_r", eq)
    zmagx = get_time_value("magnetic_axis_z", eq)

    simagx = (get_time_value("psi_axis", eq) / (2 * np.pi))
    sibdry = (get_time_value("psi_boundary", eq) / (2 * np.pi))

    psi_norm = np.asarray(eq["psi_norm"].values, dtype=float)

    fpol = get_profile("f", eq)
    pres = get_profile("pressure", eq)
    ffprim = get_profile("f_df_dpsi", eq)
    pprime = get_profile("dpressure_dpsi", eq)
    qpsi = get_profile("q", eq)

    npsi = len(psi_norm)

    # Plasma current [A]
    cpasma = get_time_value("ip", eq)

    # Vacuum toroidal field [T] at reference radius [m]
    bcentr = get_time_value("bvac_val", eq)
    rcentr = get_time_value("bvac_r", eq)

    rbdry = np.asarray(
        eq["lcfs_r"].isel(time=time_idx).values,
        dtype=float
    )

    zbdry = np.asarray(
        eq["lcfs_z"].isel(time=time_idx).values,
        dtype=float
    )

    # Remove padded NaN entries, if any.
    valid_boundary = (
        np.isfinite(rbdry) &
        np.isfinite(zbdry)
    )

    rbdry = rbdry[valid_boundary]
    zbdry = zbdry[valid_boundary]

    nbdry = len(rbdry)
    nlim = len(limiter_r)

    data = {
        # Grid dimensions
        "nx": nx,
        "ny": ny,

        # Computational domain
        "rdim": rdim,
        "zdim": zdim,
        "rleft": rleft,
        "zmid": zmid,

        # Reference toroidal field
        "rcentr": rcentr,
        "bcentr": bcentr,

        # Magnetic axis
        "rmagx": rmagx,
        "zmagx": zmagx,

        # Poloidal flux
        "simagx": simagx,
        "sibdry": sibdry,
        "psi": psi_grid,

        # Plasma current
        "cpasma": cpasma,

        # Equilibrium profiles
        "fpol": fpol,
        "pres": pres,
        "ffprime": ffprim,
        "pprime": pprime,
        "qpsi": qpsi,

        # LCFS
        "nbdry": nbdry,
        "rbdry": rbdry,
        "zbdry": zbdry,

        # Limiter
        "nlim": nlim,
        "rlim": limiter_r,
        "zlim": limiter_z, 
    }

    output_file = os.path.join(
        OUTPUT_DIR,
        f"MAST_geqdsk_{SHOT}_{actual_time:.3f}s"
    )

    with open(output_file, "w") as f:
        geqdsk.write(data, f, label="FAIR-MAST", shot=SHOT, time=int(round(actual_time * 1000)))

def build_ne_te(shot, time):

    store = access_shot(shot)

    thomson = xr.open_zarr(store, group='thomson_scattering')

    times = thomson["time"].values

    ne_counts = thomson["n_e"].count(
        dim="major_radius"
    ).values

    te_counts = thomson["t_e"].count(
        dim="major_radius"
    ).values

    valid_times = (
        (ne_counts > 0) &
        (te_counts > 0) &
        np.isfinite(times)
    )

    valid_indices = np.where(valid_times)[0]

    time_idx = valid_indices[np.argmin(np.abs(times[valid_indices] - time))]
    actual_time = float(times[time_idx])

    R_th = np.asarray(
        thomson["major_radius"].values, 
        dtype=float)

    Ne = np.asarray(
        thomson["n_e"].isel(time=time_idx).values,
        dtype=float) * 1e-20 # conversion to 10^20 m^-3

    Te = np.asarray(
        thomson["t_e"].isel(time=time_idx).values,
        dtype=float) * 1e-3 # conversion to KeV

    # Load the equilibrium nearest to the selected Thomson time.
    equilibrium = xr.open_zarr(store, group="equilibrium")
    eq_times = np.asarray(equilibrium["time"].values, dtype=float)
    eq_time_idx = int(np.argmin(np.abs(eq_times - actual_time)))
    eq_time = float(eq_times[eq_time_idx])

    # Extract R and Z coordinate arrays.
    eq_R = np.asarray(equilibrium["major_radius"].values, dtype=float)
    eq_Z = np.asarray(equilibrium["z"].values, dtype=float)
    psi_grid = np.asarray(
        equilibrium["psi"].isel(time=eq_time_idx).values,
        dtype=float)

    # Ensure coordinate arrays are strictly ascending for interpolation.
    r_order = np.argsort(eq_R)
    z_order = np.argsort(eq_Z)
    eq_R = eq_R[r_order]
    eq_Z = eq_Z[z_order]
    psi_grid = psi_grid[np.ix_(z_order, r_order)]

    if (np.any(np.diff(eq_R) <= 0) or np.any(np.diff(eq_Z) <= 0)):
        raise ValueError("Equilibrium R and Z coordinates must be unique.")

    psi_interp = RegularGridInterpolator(
        (eq_Z, eq_R),
        psi_grid,
        bounds_error=False,
        fill_value=np.nan)

    # Assume: all Thomson scattering volumes at the nominal measurement height.
    Z_th = np.full_like(R_th, THOMSON_Z, dtype=float)
    psi_th = psi_interp(np.column_stack((Z_th, R_th)))

    psi_axis = float(
        equilibrium["psi_axis"].isel(time=eq_time_idx).values)
    psi_boundary = float(
        equilibrium["psi_boundary"].isel(time=eq_time_idx).values)

    psi_denominator = psi_boundary - psi_axis
    if not np.isfinite(psi_denominator) or np.isclose(psi_denominator, 0.0):
        raise ValueError("Invalid equilibrium: psi_boundary - psi_axis is zero or non-finite.")

    psi_N = (psi_th - psi_axis) / psi_denominator

    mask_ne = (
        np.isfinite(psi_N) &
        (psi_N >= 0.0) & 
        np.isfinite(Ne)
    )

    mask_te = (
        np.isfinite(psi_N) &
        (psi_N >= 0.0) &
        np.isfinite(Te)
    )

    psi_N_ne = psi_N[mask_ne]
    psi_N_te = psi_N[mask_te]
    Ne = Ne[mask_ne]
    Te = Te[mask_te]

    ne_data = np.column_stack((psi_N_ne, Ne))
    te_data = np.column_stack((psi_N_te, Te))

    output_ne = os.path.join(
        OUTPUT_DIR,
        f"MAST_Ne_{shot}_{actual_time:.3f}s"
    )

    output_te = os.path.join(
        OUTPUT_DIR,
        f"MAST_Te_{shot}_{actual_time:.3f}s"
    )

    header_ne = (
        f"FAIR-MAST N_e\n"
        f"Shot: {shot}\n"
        f"Time: {actual_time:.3f} s\n"
        f"psi_N,n_e[10^20 m^-3]"
    )

    header_te = (
        f"FAIR-MAST T_e\n"
        f"Shot: {shot}\n"
        f"Time: {actual_time:.3f} s\n"
        f"psi_N,t_e[KeV]"
    )

    np.savetxt(
        output_ne,
        ne_data,
        delimiter=',',
        header=header_ne,
        comments="# ",
        fmt="%.10e"
    )

    np.savetxt(
        output_te,
        te_data,
        delimiter=',',
        header=header_te,
        comments="# ",
        fmt="%.10e"
    )

if __name__ == '__main__':
    print(f"Processing shot {SHOT} at requested time {TIME}s")

    print("Building equilibrium...")
    build_equilibrium(SHOT, TIME)

    print("Building Thomson profiles...")
    build_ne_te(SHOT, TIME)

    print("Finished.")