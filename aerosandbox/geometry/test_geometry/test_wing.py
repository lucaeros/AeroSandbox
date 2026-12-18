from aerosandbox import Wing, WingXSec, Airfoil, ControlSurface
import aerosandbox.numpy as np
import pytest


def w() -> Wing:
    wing = Wing(
        name="MyWing",
        xsecs=[
            WingXSec(
                xyz_le=np.array([1, 1, 0]),
                chord=0.5,
                twist=5,
                airfoil=Airfoil("mh60"),
                control_surfaces=[
                    ControlSurface(
                        symmetric=True,
                    )
                ],
            ),
            WingXSec(
                xyz_le=np.array([2, 2, 0]),
                chord=0.5,
                twist=5,
                airfoil=Airfoil("mh60"),
                control_surfaces=[ControlSurface(symmetric=True)],
            ),
        ],
        symmetric=True,
    ).translate(np.array([1, 2, 3]))
    return wing


def test_span():
    assert w().span() == pytest.approx(2)


def test_area():
    assert w().area() == pytest.approx(1)


def test_aspect_ratio():
    assert w().aspect_ratio() == pytest.approx(4)


def test_is_entirely_symmetric():
    assert w().is_entirely_symmetric()


def test_mean_geometric_chord():
    assert w().mean_geometric_chord() == pytest.approx(0.5)


def test_mean_aerodynamic_chord():
    assert w().mean_aerodynamic_chord() == pytest.approx(0.5)


def test_mean_twist_angle():
    assert w().mean_twist_angle() == pytest.approx(5)


def test_mean_sweep_angle():
    assert w().mean_sweep_angle() == pytest.approx(45)


def test_aerodynamic_center():
    ac = w().aerodynamic_center()

    assert ac[0] == pytest.approx(1 + 1.5 + 1 / 8, abs=2e-2)
    assert ac[1] == pytest.approx(0)
    assert ac[2] == pytest.approx(3, abs=2e-2)


def test_mesh_line_with_iterable_x_nondim():
    """
    mesh_line() should accept an iterable x_nondim (one value per xsec) with
    add_camber=True; each xsec's camber must be evaluated at that xsec's own
    x_nondim value. Previously, this raised a broadcast ValueError (or gave
    wrong points) because the full x_nondim iterable was passed to
    local_camber().
    """
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0, airfoil=Airfoil("naca4412")),
            WingXSec(xyz_le=[0, 1, 0], chord=0.8, airfoil=Airfoil("naca4412")),
            WingXSec(xyz_le=[0.1, 2, 0], chord=0.5, airfoil=Airfoil("naca4412")),
            WingXSec(xyz_le=[0.2, 3, 0], chord=0.3, airfoil=Airfoil("naca4412")),
        ]
    )

    x_nondims = [0.25, 0.3, 0.35, 0.4]
    points = wing.mesh_line(x_nondim=x_nondims, add_camber=True)

    assert len(points) == len(wing.xsecs)

    ### Each point should match the scalar-input result at that cross-section:
    for i, x_nondim in enumerate(x_nondims):
        points_scalar = wing.mesh_line(x_nondim=x_nondim, add_camber=True)
        assert np.allclose(points[i], points_scalar[i])

    ### Wrong-length iterables should be rejected:
    with pytest.raises(ValueError):
        wing.mesh_line(x_nondim=[0.25, 0.3], add_camber=True)


def test_aerodynamic_center_with_symbolic_geometry():
    """Wing.aerodynamic_center() should work when the geometry itself is made of
    optimization variables (regression test: the twist-axis validity check used
    a numeric branch, which raised 'Can only determine truth value of a numeric
    MX' for symbolic spans)."""
    import aerosandbox as asb

    opti = asb.Opti()
    half_span = opti.variable(init_guess=3, lower_bound=1)
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, 0, 0], chord=1, twist=2, airfoil=asb.Airfoil("naca0012")
            ),
            asb.WingXSec(
                xyz_le=[0.2, half_span, 0.2],
                chord=0.6,
                twist=0,
                airfoil=asb.Airfoil("naca0012"),
            ),
        ],
        symmetric=True,
    )

    ac = wing.aerodynamic_center()  # should not raise
    opti.minimize(ac[0])
    sol = opti.solve(verbose=False)

    assert np.all(np.isfinite(sol(ac)))


def arched_wing(n_ribs: int = 9) -> Wing:
    """Tapered, twisted wing on a circular arc in the front view (ribs equally spaced in arc
    length), with two different airfoils."""
    R = 5.0
    theta = np.linspace(0, np.pi / 3, n_ribs)
    return Wing(
        xsecs=[
            WingXSec(
                xyz_le=np.array([0.1 * i, R * np.sin(t), R * np.cos(t) - R]),
                chord=2.0 - 1.2 * (i / (n_ribs - 1)) ** 2,
                twist=5.0 - 3.0 * (i / (n_ribs - 1)) ** 3,
                airfoil=Airfoil("naca2412") if i < n_ribs // 2 else Airfoil("naca0012"),
            )
            for i, t in enumerate(theta)
        ],
        symmetric=True,
    )


def _arc_length_yz(wing: Wing):
    le = np.array([np.asarray(xsec.xyz_le, dtype=float) for xsec in wing.xsecs])
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(le[:, 1]), np.diff(le[:, 2])))])


def test_resample_sections_endpoints_and_spacing():
    wing = arched_wing()
    new = wing.resample_sections(20)
    assert len(new.xsecs) == 21
    assert new.symmetric
    assert np.allclose(new.xsecs[0].xyz_le, wing.xsecs[0].xyz_le)
    assert np.allclose(new.xsecs[-1].xyz_le, wing.xsecs[-1].xyz_le)
    ds = np.diff(_arc_length_yz(new))
    assert np.all(ds > 0)
    assert ds[-1] < 0.6 * ds[0]  # default blend: clustered toward the tip
    ds_sine = np.diff(_arc_length_yz(wing.resample_sections(20, tip_clustering=1.0)))
    assert ds_sine[-1] < 0.1 * ds_sine[0]  # pure sine spacing
    ds_uniform = np.diff(_arc_length_yz(wing.resample_sections(20, tip_clustering=0.0)))
    assert ds_uniform.max() / ds_uniform.min() < 1.2  # near uniform (PCHIP arc vs polyline)


def test_resample_sections_reproduces_xsecs():
    # with linear spacing and 8 sub-sections per cell, every original xsec is a station
    wing = arched_wing()
    for interpolation in ("pchip", "linear"):
        new = wing.resample_sections(
            64, spacing_function=np.linspace, interpolation=interpolation
        )
        for i, xsec in enumerate(wing.xsecs):
            n = new.xsecs[8 * i]
            assert np.allclose(n.xyz_le, xsec.xyz_le, atol=1e-9)
            assert n.chord == pytest.approx(xsec.chord)
            assert n.twist == pytest.approx(xsec.twist)


def test_resample_sections_geometry():
    wing = arched_wing()
    new = wing.resample_sections(40)
    assert new.area() == pytest.approx(wing.area(), rel=0.01)
    chords = np.array([xsec.chord for xsec in new.xsecs])
    twists = np.array([xsec.twist for xsec in new.xsecs])
    # PCHIP does not overshoot monotonic data
    assert np.all(np.diff(chords) <= 1e-12)
    assert np.all(np.diff(twists) <= 1e-12)


def test_resample_sections_invalid():
    with pytest.raises(ValueError):
        arched_wing().resample_sections(0)
    with pytest.raises(ValueError):
        arched_wing().resample_sections(10, interpolation="cubic")
    with pytest.raises(ValueError):
        arched_wing().resample_sections(10, tip_clustering=1.5)


def _te_points(wing: Wing):
    return np.array([wing._compute_xyz_te_of_WingXSec(i) for i in range(len(wing.xsecs))])


def _pitched_copy(wing: Wing, angle_deg: float, origin):
    """Rigid rotation of the wing about the geometry y-axis through `origin` (nose up for
    angle > 0), rebuilt from its leading and trailing edges."""
    th = np.radians(angle_deg)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    origin = np.asarray(origin, dtype=float)
    rot = lambda p: (np.asarray(p, dtype=float) - origin) @ R.T + origin
    te = np.array([rot(p) for p in _te_points(wing)])
    new = Wing(
        xsecs=[
            WingXSec(xyz_le=rot(xsec.xyz_le), chord=xsec.chord, twist=xsec.twist,
                     airfoil=xsec.airfoil)
            for xsec in wing.xsecs
        ],
        symmetric=wing.symmetric,
    )
    return new.orient_xsecs_to_trailing_edges(te), rot


def test_in_plane_rotation_default_is_unchanged():
    wing = arched_wing()
    pts0, faces0 = wing.mesh_thin_surface(method="quad", chordwise_resolution=4)
    for xsec in wing.xsecs:
        xsec.in_plane_rotation = 0.0
    pts1, faces1 = wing.mesh_thin_surface(method="quad", chordwise_resolution=4)
    assert np.array_equal(pts0, pts1) and np.array_equal(faces0, faces1)
    assert "in_plane_rotation" not in repr(wing.xsecs[0])


def test_orient_xsecs_to_trailing_edges():
    wing = arched_wing()
    te = _te_points(wing)
    twists = np.array([xsec.twist for xsec in wing.xsecs])
    # an asb wing oriented to its own trailing edges: unchanged, no in-plane rotation
    wing.orient_xsecs_to_trailing_edges(te)
    assert np.allclose([xsec.twist for xsec in wing.xsecs], twists, atol=1e-9)
    assert np.allclose([xsec.in_plane_rotation for xsec in wing.xsecs], 0.0, atol=1e-9)
    # pitched as a whole: the ribs need an in-plane rotation, trailing edges reproduced
    pitched, rot = _pitched_copy(wing, 3.0, wing.xsecs[0].xyz_le)
    assert np.allclose(_te_points(pitched), [rot(p) for p in te], atol=1e-9)
    psi = np.array([xsec.in_plane_rotation for xsec in pitched.xsecs])
    assert np.abs(psi).max() > 1.0
    assert "in_plane_rotation" in repr(pitched.xsecs[-1])
    with pytest.raises(ValueError):
        wing.orient_xsecs_to_trailing_edges(te[:-1])


def test_in_plane_rotation_carried_by_subdivide_and_resample():
    pitched, _ = _pitched_copy(arched_wing(), 3.0, [0, 0, 0])
    psi = np.array([xsec.in_plane_rotation for xsec in pitched.xsecs])
    sub = pitched.subdivide_sections(2)
    assert np.allclose([xsec.in_plane_rotation for xsec in sub.xsecs[::2]], psi)
    res = pitched.resample_sections(64, spacing_function=np.linspace)
    psi_res = np.array([xsec.in_plane_rotation for xsec in res.xsecs])
    assert psi_res[0] == pytest.approx(psi[0]) and psi_res[-1] == pytest.approx(psi[-1])
    assert np.abs(psi_res).max() == pytest.approx(np.abs(psi).max(), rel=0.02)


def test_pitched_wing_same_aerodynamics():
    """A wing pitched 3 deg nose up, rebuilt from its LE/TE, at alpha - 3 gives the same
    forces and moments as the original at alpha (symmetric airfoil, wake along the wind)."""
    import aerosandbox as asb

    wing = arched_wing()
    for xsec in wing.xsecs:
        xsec.airfoil = Airfoil("naca0012")
    ref = np.array([0.5, 0.0, -1.0])
    pitched, rot = _pitched_copy(wing, 3.0, [0, 0, 0])
    out = []
    for w_, ref_, shift in ((wing, ref, 0.0), (pitched, rot(ref), -3.0)):
        airplane = asb.Airplane(wings=[w_], xyz_ref=list(ref_), s_ref=10.0, c_ref=1.5, b_ref=10.0)
        r = asb.VortexLatticeMethod(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=10, alpha=4.0 + shift),
            spanwise_resolution=1,  # meshed on the xsecs (subdividing interpolates angles)
            chordwise_resolution=6,
            align_trailing_vortices_with_wind=True,
        ).run()
        out.append([float(r["CL"]), float(r["CD"]), float(r["Cm"])])
    assert np.allclose(out[0], out[1], rtol=1e-6, atol=1e-9)


if __name__ == "__main__":
    pytest.main()
