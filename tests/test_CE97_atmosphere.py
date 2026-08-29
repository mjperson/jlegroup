"""CE97 Atmosphere builders: injected constants and the unified refractivity path.

Until 2026-07-15 the three Atmosphere classes hardcoded their own R/G/kB
(2014-2018 vintages) and converted nu_STP with a 1-bar reference state —
~1.3% above the package's 1-atm Loschmidt convention, the documented
"class-internal refractivity" gotcha. The migration injects a
physicalData.ConstantSet (default DEFAULT_CONSTANTS = CODATA2022) and
unifies the conversion, closing that gotcha: the class Refractivity column
now equals physicalData.refractivity() exactly, under either vintage.

Migration characterization (2026-07-15, vs the pre-migration hardcodes):
temperature columns unchanged; pressure/number-density shifted <= 2e-5
(kB -3.5e-7, G +2.2e-8 accumulated hydrostatically); refractivity column
scaled by x0.98692 (the 1-bar -> 1-atm fix). The pins below freeze the
post-migration default outputs.

Re-pinned 2026-08-28 for the RK4 stage-origin fix: the builders' rk4 call
sites had passed the already-stepped destination radius as the stage
origin, so every step's stages sampled one full interval beyond the step
(isothermal closed-form drift 2.5e-2 over ~15 scale heights at 1-km
resolution; 1.6e-7 after the fix). The iloc[0] pins sit at the reference
radius (zero integration steps) and did not move; the 650-km-aloft pins
dropped by 1.7e-2.

Anchor-snap fix (2026-08-28, found reviewing the RK4 fix): the builders
seed the reference value at the NEAREST grid point; they used to skip the
fractional first step from the true reference coordinate to that grid
point, offsetting the whole profile by O(grid spacing) — first order in
resolution — whenever the reference was off-grid. The closed-form tests
at the bottom of this module cover it. On-grid references take an exact
no-op branch, differentially verified bit-identical to the pre-fix
outputs — which is why none of the pins above moved this time.
"""
import numpy as np
import pytest

from jlegroup import CE97, physicalData
from jlegroup.physicalData import CODATA1986, CODATA2022, DEFAULT_CONSTANTS

COMMON = dict(
    referencePressure=17.18, referenceRadius=1200.0, planetRadius=1200.0,
    planetMass=2.1398e22, meanMolecularMass=physicalData.MOLAR_MASS["N2"],
    polarizability=None,
    refractivityAtSTP=physicalData.refractivitySTP("N2", 0.7),
    topOfAtmosphere=2500.0, resolution=1.0,
)


def iso_atmosphere(**kw):
    atm = CE97.Atmosphere(referenceTemperature=114.5, temperatureGradient=0.0,
                          **COMMON, **kw)
    atm.main()
    return atm


def test_default_constants_are_the_package_default():
    atm = iso_atmosphere()
    assert atm.constants is DEFAULT_CONSTANTS
    assert atm.r0 == float(DEFAULT_CONSTANTS.gas_constant)
    assert atm.G == float(DEFAULT_CONSTANTS.gravitational)
    assert atm.kB == float(DEFAULT_CONSTANTS.boltzmann)


@pytest.mark.parametrize("constants", [CODATA2022, CODATA1986],
                         ids=["codata2022", "codata1986"])
def test_refractivity_column_matches_physicaldata(constants):
    """The former ~1.3% class-internal gotcha is gone: identical conversion,
    whichever vintage is injected."""
    atm = iso_atmosphere(constants=constants)
    p = atm.atmosphericProfile
    nu = physicalData.refractivity(p["NumDensity"].to_numpy(), "N2", 0.7,
                                   constants=constants)
    assert p["Refractivity"].to_numpy() == pytest.approx(nu, rel=1e-14)


def test_default_output_pins():
    """Post-migration regression pins (CODATA-2022 defaults), re-derived
    2026-08-28 with the RK4 stage-origin fix (see module docstring)."""
    p = iso_atmosphere().atmosphericProfile
    assert p["NumDensity"].iloc[0] == pytest.approx(1.0867618643280858e22, rel=1e-12)
    assert p["Refractivity"].iloc[0] == pytest.approx(1.2011729796843493e-07, rel=1e-12)
    assert p["NumDensity"].iloc[650] == pytest.approx(4.931606864101596e16, rel=1e-12)
    assert p["Refractivity"].iloc[650] == pytest.approx(5.450792032757947e-13, rel=1e-12)


def test_vintage_switch_moves_hydrostatics_as_G_predicts():
    """CODATA-1986 G is 2.56e-4 smaller -> larger scale height -> higher
    pressure aloft; a per-mille-class effect over ~38 scale heights, and the
    temperature column must not move at all."""
    p22 = iso_atmosphere().atmosphericProfile
    p86 = iso_atmosphere(constants=CODATA1986).atmosphericProfile
    ratio = p86["Pressure"].iloc[1299] / p22["Pressure"].iloc[1299]
    assert 1.001 < ratio < 1.01
    assert (p86["Temperature"] == p22["Temperature"]).all()


def test_tprofile_class_accepts_constants():
    r = np.arange(1200.0, 1501.0, 1.0)
    t = np.full_like(r, 114.5)
    for constants in (None, CODATA1986):
        atm = CE97.AtmospherefromTprofile(
            referencePressure=17.18, referenceRadius=1200.0,
            temperatureProfile=t, radius=r, planetRadius=1200.0,
            planetMass=2.1398e22,
            meanMolecularMass=physicalData.MOLAR_MASS["N2"],
            polarizability=None,
            refractivityAtSTP=physicalData.refractivitySTP("N2", 0.7),
            constants=constants,
        )
        atm.main()
        used = constants or DEFAULT_CONSTANTS
        p = atm.atmosphericProfile
        nu = physicalData.refractivity(p["NumDensity"].to_numpy(), "N2", 0.7,
                                       constants=used)
        assert p["Refractivity"].to_numpy() == pytest.approx(nu, rel=1e-14)


def test_tpprofile_class_accepts_constants():
    pressures = np.geomspace(17.18, 1e-4, 40)
    temps = np.full_like(pressures, 114.5)
    atm = CE97.AtmospherefromTpProfile(
        referencePressure=17.18, referenceRadius=1200.0,
        temperatureProfile=temps, pressureProfile=pressures,
        planetRadius=1200.0, planetMass=2.1398e22,
        meanMolecularMass=physicalData.MOLAR_MASS["N2"],
        polarizability=None,
        refractivityAtSTP=physicalData.refractivitySTP("N2", 0.7),
        constants=CODATA1986,
    )
    atm.main()
    assert atm.constants is CODATA1986
    p = atm.atmosphericProfile
    nu = physicalData.refractivity(p["NumDensity"].to_numpy(), "N2", 0.7,
                                   constants=CODATA1986)
    assert p["Refractivity"].to_numpy() == pytest.approx(nu, rel=1e-14)


# ---------------------------------------------------------------------------
# Anchor-snap regression tests (defect fixed 2026-08-28; present since 2021).
#
# Off-grid references are the NORMAL case: Atmosphere's arange grid contains
# referenceRadius only when (referenceRadius - planetRadius) is an exact
# multiple of resolution, and the other two classes take user grids verbatim.
# Oracle: the isothermal hydrostatic closed form, exactly the ODE the
# builders integrate at constant T,
#     p(r) = p0 * exp[(G*M*mu/(R*T)) * (1/r - 1/r0)]      (r in meters)
# and its inverse r(p) for the T-p class. Tolerances are measured residuals
# with ~5x headroom; each pre-fix error is quoted alongside and sits orders
# of magnitude above the tolerance.

M_TRITON = 2.1398e22
T_ISO = 114.5
A_ISO = (float(DEFAULT_CONSTANTS.gravitational) * M_TRITON
         * float(physicalData.MOLAR_MASS["N2"])
         / (float(DEFAULT_CONSTANTS.gas_constant) * T_ISO))  # meters


def p_iso_closed_form(r_km, p0, r0_km):
    r_m = np.asarray(r_km, dtype=float) * 1000.0
    return p0 * np.exp(A_ISO * (1.0 / r_m - 1.0 / (r0_km * 1000.0)))


def r_iso_closed_form(p, p0, r0_km):
    lnp = np.log(np.asarray(p, dtype=float) / p0)
    return 1.0 / (1.0 / (r0_km * 1000.0) + lnp / A_ISO) / 1000.0


def iso_atmosphere_at(referenceRadius, resolution=1.0):
    kw = {**COMMON, "referenceRadius": referenceRadius,
          "resolution": resolution}
    atm = CE97.Atmosphere(referenceTemperature=T_ISO, temperatureGradient=0.0,
                          **kw)
    atm.main()
    return atm


def iso_tpprofile_at(referencePressure, referenceRadius, npoints=40):
    pressures = np.geomspace(17.18, 1e-4, npoints)
    atm = CE97.AtmospherefromTpProfile(
        referencePressure=referencePressure, referenceRadius=referenceRadius,
        temperatureProfile=np.full_like(pressures, T_ISO),
        pressureProfile=pressures,
        planetRadius=1200.0, planetMass=M_TRITON,
        meanMolecularMass=physicalData.MOLAR_MASS["N2"],
        polarizability=None,
        refractivityAtSTP=physicalData.refractivitySTP("N2", 0.7),
    )
    atm.main()
    return atm


def test_atmosphere_off_grid_reference_matches_closed_form():
    """referenceRadius 1237.3 on the 1-km arange grid from 1200 (nearest
    grid point 1237, snap 0.3 km ~ 1% of a 34-km scale height): the snap
    used to offset the whole profile by 8.2e-3; measured 1.8e-8 fixed."""
    atm = iso_atmosphere_at(1237.3)
    exact = p_iso_closed_form(atm.radialDistance, 17.18, 1237.3)
    assert atm.pressureProfile == pytest.approx(exact, rel=1e-7)


def test_atmosphere_off_grid_error_is_fourth_order_in_resolution():
    """Halving the resolution must shrink the closed-form residual at
    fourth order, ~16x (measured 16.2x); the pre-fix snap error was first
    order — it only tracked the snap distance (measured ratio 1.5x)."""
    err = []
    for res in (1.0, 0.5):
        atm = iso_atmosphere_at(1237.3, resolution=res)
        exact = p_iso_closed_form(atm.radialDistance, 17.18, 1237.3)
        err.append(np.max(np.abs(atm.pressureProfile / exact - 1.0)))
    assert err[0] / err[1] > 8


def test_atmosphere_reference_beyond_grid_top():
    """A reference above the last grid point (2503.7 vs grid top 2499) is
    reached by sub-stepped integration, not a snap (which was 4.7 km here,
    a 3e-2 offset); measured 2.3e-8 fixed."""
    kw = {**COMMON, "referenceRadius": 2503.7, "referencePressure": 1e-11}
    atm = CE97.Atmosphere(referenceTemperature=T_ISO, temperatureGradient=0.0,
                          **kw)
    atm.main()
    exact = p_iso_closed_form(atm.radialDistance, 1e-11, 2503.7)
    assert atm.pressureProfile == pytest.approx(exact, rel=1e-7)


def test_tprofile_off_grid_reference_matches_closed_form():
    """Same defect in the user-radius-grid class: reference 1250.4 on a
    1-km grid snapped 0.4 km (a 1.1e-2 offset); measured 1.3e-8 fixed."""
    r = np.arange(1200.0, 1501.0, 1.0)
    atm = CE97.AtmospherefromTprofile(
        referencePressure=17.18, referenceRadius=1250.4,
        temperatureProfile=np.full_like(r, T_ISO), radius=r,
        planetRadius=1200.0, planetMass=M_TRITON,
        meanMolecularMass=physicalData.MOLAR_MASS["N2"],
        polarizability=None,
        refractivityAtSTP=physicalData.refractivitySTP("N2", 0.7),
    )
    atm.main()
    exact = p_iso_closed_form(atm.radialDistance, 17.18, 1250.4)
    assert atm.pressureProfile == pytest.approx(exact, rel=1e-7)


def test_tpprofile_off_grid_reference_matches_closed_form():
    """1.0 Pa is not on the 40-point geomspace pressure grid (nearest
    1.064 Pa): the snap used to offset the whole radius profile by 2.7e-3
    (2-3 km); measured 3.0e-5 fixed — the coarse-grid (0.31 scale heights
    per step) RK4 accuracy scale, same as the stage-origin fix's 3.9e-5."""
    atm = iso_tpprofile_at(1.0, 1300.0)
    exact = r_iso_closed_form(atm.pressureProfile, 1.0, 1300.0)
    assert atm.radialDistance == pytest.approx(exact, rel=1e-4)


def test_tpprofile_off_grid_error_is_fourth_order_in_grid_spacing():
    """Halving the geomspace intervals (40 -> 79 points) must shrink the
    closed-form residual ~16x (measured 15.9x); pre-fix it did not shrink
    at all (measured 1.01x — refinement barely moves the snap distance)."""
    err = []
    for npoints in (40, 79):
        atm = iso_tpprofile_at(1.0, 1300.0, npoints=npoints)
        exact = r_iso_closed_form(atm.pressureProfile, 1.0, 1300.0)
        err.append(np.max(np.abs(atm.radialDistance / exact - 1.0)))
    assert err[0] / err[1] > 8


def test_tpprofile_reference_beyond_grid_pressure():
    """A reference pressure beyond the grid maximum (30 Pa vs 17.18) is
    reached by sub-stepped integration, not a snap (which was 0.56 scale
    heights here, a 1.6e-2 radius offset); measured 4.0e-5 fixed."""
    atm = iso_tpprofile_at(30.0, 1190.0)
    exact = r_iso_closed_form(atm.pressureProfile, 30.0, 1190.0)
    assert atm.radialDistance == pytest.approx(exact, rel=2e-4)


def test_on_grid_reference_is_an_exact_no_op():
    """When the reference IS a grid point, the fractional first step must
    not run at all: the grid point keeps the reference value bit-exactly.
    (Differentially verified 2026-08-28: every builder output for on-grid
    references is bit-identical to pre-fix main, so no pin above moved.)"""
    atm = iso_atmosphere_at(1250.0)  # 1250 = 1200 + 50*1.0 -> on-grid, k=50
    assert atm.pressureProfile[50] == 17.18
    pressures = np.geomspace(17.18, 1e-4, 40)
    atm = iso_tpprofile_at(float(pressures[9]), 1300.0)
    assert atm.radialDistance[9] == 1300.0
