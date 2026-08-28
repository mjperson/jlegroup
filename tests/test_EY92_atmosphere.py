"""Atmosphere generation from a fitted EY92 (r_h, lambda_hi, b) model.

Validation layers:

1. Round trip against the physical-input class: a model built from
   (p0, T0, r0, M, mu) must be recovered by the interpretation methods
   at the reference radius and across the profile.
2. Hydrostatic cross-check against CE97.Atmosphere (independent RK4
   integration of the same physical inputs).
3. Full circle for the Saunders workflow: fitted parameters ->
   atmosphericProfile -> CE97 forward model -> the same light curve the
   EY92 model itself produces.
4. from_boundary_fit mapping from an EPQ03 BoundaryFitResult.
"""
import numpy as np
import pytest

from jlegroup import CE97, EPQ03, EY92, physicalData

D = 30 * physicalData.AU_KM

PHYS = dict(
    referencePressure=0.14,       # Pa
    referenceTemperature=104.0,   # K
    referenceRadius=1250.0,       # km
    planetMass=1.3e22,            # kg
    meanMolecularMass=physicalData.MOLAR_MASS["N2"],
)


def _physical_model(b, a=0.0):
    return EY92.ElliotYoung1992Model(
        planetDistance=D, position=np.array([1200.0]),
        temperatureExponent=b, molecularWeightExponent=a, **PHYS,
    )


def _half_light_of(model, f=0.5):
    lo, hi = 0.3 * model.referenceRadius, 4.0 * model.referenceRadius
    args = (model.planetDistance, model.referenceRadius, model.nu0,
            model.lambda_g0, model.a, model.b)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if EY92.phi_ref(mid, *args) < f:
            lo = mid
        else:
            hi = mid
    r_h = 0.5 * (lo + hi)
    lam_true = float(EY92.lambda_g(r_h, model.referenceRadius,
                                   model.lambda_g0, model.a, model.b))
    return r_h, lam_true + (3.0 * model.a + 5.0 * model.b) / 2.0


# ---------------------------------------------------------------------------
# 1. Round trip vs the physical-input class
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("b", [0.0, -0.6])
def test_point_functions_recover_physical_reference_values(b):
    phys = _physical_model(b)
    r_h, lam_hi = _half_light_of(phys)
    r0 = PHYS["referenceRadius"]
    common = dict(r_h=r_h, lambda_hi=lam_hi, b=b)

    t0 = EY92.temperature_from_fit(
        r0, planetMass=PHYS["planetMass"],
        meanMolecularMass=PHYS["meanMolecularMass"], **common)
    assert t0 == pytest.approx(PHYS["referenceTemperature"], rel=1e-9)
    assert isinstance(t0, float)  # scalar in -> float out

    n0_expected = PHYS["referencePressure"] / (
        physicalData.DEFAULT_CONSTANTS.boltzmann * PHYS["referenceTemperature"])
    n0 = EY92.number_density_from_fit(r0, planetDistance=D, **common)
    assert n0 == pytest.approx(n0_expected, rel=1e-8)

    p0 = EY92.pressure_from_fit(
        r0, planetDistance=D, planetMass=PHYS["planetMass"],
        meanMolecularMass=PHYS["meanMolecularMass"], **common)
    assert p0 == pytest.approx(PHYS["referencePressure"], rel=1e-8)


@pytest.mark.parametrize("a,b", [(0.0, 0.0), (0.0, -0.6), (0.3, -0.4)])
def test_profile_matches_physical_model_methods_across_radii(a, b):
    """Traditional-model interpretation == physical-model interpretation."""
    phys = _physical_model(b, a)
    r_h, lam_hi = _half_light_of(phys)
    radii = np.linspace(1150.0, 1500.0, 8)

    # meanMolecularMass is defined AT the model's reference radius
    # (r0 = 1250 for the physical model, r_h for the fit form), so for
    # a != 0 the fit side takes mu referred to r_h  [Eq. 3.1].
    mu_at_rh = PHYS["meanMolecularMass"] * (r_h / PHYS["referenceRadius"]) ** (-a)
    prof_fit = EY92.atmosphere_from_fit(
        radii, r_h, lam_hi, b, planetDistance=D, a=a,
        planetMass=PHYS["planetMass"], meanMolecularMass=mu_at_rh)
    prof_phys = phys.atmosphericProfile(radii)  # no extra inputs needed

    assert list(prof_fit.columns) == [
        "Radius", "Temperature", "Pressure", "NumDensity", "Refractivity"]
    for col in ("Temperature", "Pressure", "NumDensity", "Refractivity"):
        assert prof_fit[col].to_numpy() == pytest.approx(
            prof_phys[col].to_numpy(), rel=2e-8), col

    # T follows the power law and p = n k T internally.
    t = prof_fit.Temperature.to_numpy()
    assert t == pytest.approx(t[0] * (radii / radii[0]) ** b, rel=1e-12)
    assert prof_fit.Pressure.to_numpy() == pytest.approx(
        prof_fit.NumDensity.to_numpy()
        * physicalData.DEFAULT_CONSTANTS.boltzmann * t, rel=1e-14)


def test_constants_vintage_switch_propagates():
    phys = _physical_model(0.0)
    r_h, lam_hi = _half_light_of(phys)
    kwargs = dict(r_h=r_h, lambda_hi=lam_hi, b=0.0, planetDistance=D)
    n_2022 = EY92.number_density_from_fit(1250.0, **kwargs)
    n_1986 = EY92.number_density_from_fit(
        1250.0, constants=physicalData.CODATA1986, **kwargs)
    ratio = (physicalData.CODATA1986.loschmidt
             / physicalData.DEFAULT_CONSTANTS.loschmidt)
    assert n_1986 / n_2022 == pytest.approx(ratio, rel=1e-12)


def test_traditional_model_requires_interpretation_inputs():
    m = EY92.ElliotYoung1992ModelTraditional(
        radiusHalfLight=1215.0, lambdaHalfLight=22.5, b=0.0,
        planetDistance=D, position=np.empty(0))
    with pytest.raises(ValueError, match="planetMass"):
        m.temperature(1250.0)
    # refractivity alone needs nothing extra
    assert float(m.refractivity(m.radiusHalfLight)) > 0.0


# ---------------------------------------------------------------------------
# 2. Hydrostatic cross-check vs CE97.Atmosphere (independent RK4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("b", [0.0, -0.5])
def test_profile_matches_ce97_rk4_hydrostatic_integration(b):
    phys = _physical_model(b)
    r_h, lam_hi = _half_light_of(phys)
    atm = CE97.Atmosphere(
        referencePressure=PHYS["referencePressure"],
        referenceTemperature=PHYS["referenceTemperature"],
        referenceRadius=PHYS["referenceRadius"],
        planetRadius=1100.0,
        planetMass=PHYS["planetMass"],
        meanMolecularMass=PHYS["meanMolecularMass"],
        polarizability=None,
        refractivityAtSTP=physicalData.refractivitySTP("N2", 0.7),
        temperatureGradient=b,
        topOfAtmosphere=1600.0,
        resolution=1.0,
    )
    atm.main()
    radii = atm.radialDistance
    mine = EY92.atmosphere_from_fit(
        radii, r_h, lam_hi, b, planetDistance=D,
        planetMass=PHYS["planetMass"],
        meanMolecularMass=PHYS["meanMolecularMass"])
    # Reference-side limitation (documented, like the steep-clear
    # precedent): CE97.Atmosphere's rk4 call passes the ALREADY-stepped
    # radius as the stage origin, so its stages sample one step beyond
    # the integration interval; the resulting drift reaches ~7e-3 over
    # this 500 km span (measured 2026-08-28). The EY92 closed form is
    # the exact solution of the same hydrostatic ODE (both anchor at
    # the reference radius, where they agree exactly), so the tolerance
    # documents CE97's integrator, not the profile generation.
    rel = np.abs(mine.NumDensity.to_numpy() / atm.numberdensityProfile - 1)
    assert float(rel.max()) < 1.5e-2
    k = int(np.argmin(np.abs(radii - PHYS["referenceRadius"])))
    assert rel[k] < 1e-8  # exact at the shared anchor


# ---------------------------------------------------------------------------
# 3. Full circle: fit params -> profile -> CE97 -> light curve
# ---------------------------------------------------------------------------


def test_generated_atmosphere_reproduces_light_curve_through_ce97():
    b = -0.5
    phys = _physical_model(b)
    r_h, lam_hi = _half_light_of(phys)
    # Table top far above the outermost ray: CE97 truncates the theta
    # integral at the table edge, and nu falls off slowly for b = -0.5
    # (11% of the rho = 1700 integrand lay beyond a 2200 km top).
    radii = np.arange(1050.0, 3000.0, 1.0)
    profile = EY92.atmosphere_from_fit(
        radii, r_h, lam_hi, b, planetDistance=D,
        planetMass=PHYS["planetMass"],
        meanMolecularMass=PHYS["meanMolecularMass"])

    rho = np.array([1150.0, 1250.0, 1400.0, 1600.0])
    ce = CE97.ChamberlainElliot1997Model(
        refractivityProfile=profile.Refractivity.to_numpy(),
        radialDistance=radii, planetDistance=D, position=rho)
    ce.main()

    ey = EY92.ElliotYoung1992ModelTraditional(
        radiusHalfLight=r_h, lambdaHalfLight=lam_hi, b=b,
        planetDistance=D, position=rho)
    maxrel = float(np.max(np.abs(
        np.asarray(ce.focusedFlux) / ey.main() - 1)))
    print(f"fit->profile->CE97 vs EY92 curve: max rel = {maxrel:.2e}")
    assert maxrel < 3e-6  # CE97-numerics level (cf. two-limb cross-check)


# ---------------------------------------------------------------------------
# 4. from_boundary_fit (EPQ03 -> EY92)
# ---------------------------------------------------------------------------


def test_from_boundary_fit_maps_epq03_result():
    fit = EPQ03.BoundaryFitResult(
        values=dict(background=0.0, slope=0.0, full_scale=1.0,
                    r_h=1214.7, lambda_hi=22.41, b=-0.55),
        fitted=("r_h", "lambda_hi", "b"),
        errors=dict(r_h=3.0, lambda_hi=0.8, b=0.4),
        correlation=np.eye(3), covariance=np.eye(3),
        rms=0.01, chi2=100.0, dof=97, y_ref=1214.7, d=D,
        order=2, variant="corrected",
    )
    m = EY92.ElliotYoung1992ModelTraditional.from_boundary_fit(fit)
    assert m.radiusHalfLight == 1214.7
    assert m.lambdaHalfLight == 22.41
    assert m.b == -0.55
    assert m.planetDistance == D
    assert m.seriesOrder == 2  # carried from the fit, not the EY92 default
    prof = m.atmosphericProfile(
        np.linspace(1150, 1400, 6),
        planetMass=PHYS["planetMass"],
        meanMolecularMass=PHYS["meanMolecularMass"])
    assert np.all(np.isfinite(prof.to_numpy()))


def test_from_boundary_fit_warns_on_other_nu_h_method():
    fit = EPQ03.BoundaryFitResult(
        values=dict(background=0.0, slope=0.0, full_scale=1.0,
                    r_h=1214.7, lambda_hi=22.41, b=0.0),
        fitted=("r_h",), errors=dict(r_h=3.0),
        correlation=np.eye(1), covariance=np.eye(1),
        rms=0.01, chi2=100.0, dof=99, y_ref=1214.7, d=D,
        order=2, variant="corrected", nu_h_method="epq03-66",
    )
    with pytest.warns(UserWarning, match="nu_h_method"):
        EY92.ElliotYoung1992ModelTraditional.from_boundary_fit(fit)
