import numpy as np
import pytest
from numpy.testing import assert_allclose

from curlyoungoptic.optical_modulator import mzm, mzm_drive


def test_inverse_on_monotone_intensity_branch():
    target = np.linspace(0., .002, 102)
    u = mzm_drive(target, .002, v_pi=3., bias=.4)
    assert_allclose(u[[0, -1]], [-3.4, -.4])
    assert (np.diff(u) > 0.).all()
    field = mzm(np.sqrt(.002)*1j, u, v_pi=3., bias=.4)
    assert_allclose(abs(field)**2, target, atol=1e-18)
    assert_allclose(mzm_drive([0, .0005, .001], .001), [-1, 0, 1], atol=1e-15)


@pytest.mark.parametrize("target,incident", [(-1., 1.), (.002, .001), (0., 0.), (np.nan, 1.)])
def test_unreachable_drive_does_not_clip_silently(target, incident):
    with pytest.raises(ValueError):
        mzm_drive(target, incident)


def test_balanced_field_sign_and_quadrature():
    field = .02 - .03j
    out = mzm(field, np.arange(0, 9, 2), v_pi=4, bias=0)
    assert_allclose(out, field * np.array([1, 2**-.5, 0, -2**-.5, -1]), atol=1e-16)
    assert_allclose(mzm(field, 0, bias=0), field)
    assert_allclose(mzm(1, [-1, 1], v_pi=4, bias=2),
                    mzm(1, [1, -1], v_pi=4, bias=-2))


@pytest.mark.parametrize("er", [0, 3, 10, 30, 60])
def test_two_arms_and_extinction(er):
    drive = np.linspace(-6, 6, 202).reshape(101, 2)
    field = .03 * np.exp(1j * drive)
    eps = 10**(er/10)
    gamma = 2 * np.sqrt(eps)/(eps+1)
    arm = np.exp(1j*np.pi*(drive-2)/8)
    expected = field/2 * (np.sqrt(1+gamma)*arm + np.sqrt(1-gamma)*arm.conj())
    assert_allclose(mzm(field, drive, v_pi=4, bias=-2, extinction_db=er),
                    expected, atol=2e-17)
    peak, valley = abs(mzm(1, [0, 2], bias=0, extinction_db=er))**2
    assert_allclose([peak/valley, peak+valley], [eps, 1])


@pytest.mark.parametrize("options", [dict(v_pi=0), dict(bias=np.inf), dict(extinction_db=-1),
                                     dict(extinction_db=np.nan), dict(extinction_db=[60])])
def test_invalid_device(options):
    with pytest.raises(ValueError):
        mzm(1, 0, **options)


def test_mismatched_channels_and_complex_drive():
    with pytest.raises(ValueError):
        mzm(np.ones((4, 1)), np.ones(4))
    with pytest.raises(TypeError):
        mzm(1, 1j)


def test_mzm_preserves_input_and_complex_phase():
    drive = np.linspace(-3., 3., 41)
    incident = .02*np.exp(1j*np.linspace(0, np.pi, drive.size))
    original = incident.copy()
    output = mzm(incident, drive, v_pi=4, bias=-2, extinction_db=20)
    assert_allclose(output, incident*mzm(1, drive, v_pi=4, bias=-2, extinction_db=20))
    assert_allclose(incident, original)
    assert_allclose(drive, np.linspace(-3., 3., 41))
    assert isinstance(mzm(1., 0.), complex)


def test_mzm_large_extinction_retains_quadrature_component():
    at_null = mzm(1., 2., v_pi=2., bias=0., extinction_db=200)
    assert_allclose(at_null.imag, 1e-10, rtol=1e-14)
    assert abs(at_null.real) < 1e-15
