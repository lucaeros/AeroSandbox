import aerosandbox.numpy as np
from aerosandbox import ExplicitAnalysis
from aerosandbox.geometry import *
from aerosandbox.performance import OperatingPoint
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from aerosandbox.modeling.interpolation import InterpolatedModel
from typing import Dict, Any, List, Callable
import copy
from scipy import optimize


### Define some helper functions that take a vector and make it a Nx1 or 1xN, respectively.
# Useful for broadcasting with matrices later.
def tall(array):
    return np.reshape(array, (-1, 1))


def wide(array):
    return np.reshape(array, (1, -1))


def _monotonic_branch_indices(cl: np.ndarray) -> tuple[int, int]:
    """Start/end indices of the strictly-increasing CL branch containing cl≈0."""
    idx = int(np.argmin(np.abs(cl)))
    left = idx
    while left > 0 and cl[left - 1] < cl[left]:
        left -= 1
    right = idx
    while right < len(cl) - 1 and cl[right] < cl[right + 1]:
        right += 1
    return left, right


def _cdp_from_polar(alphas, CL, CD, cl_query):
    """Profile CD at cl_query: bspline on the unstalled CL->CD branch, with a
    linear-2*pi post-stall extrapolation evaluated in CD(alpha) space."""
    lo, hi = _monotonic_branch_indices(CL)
    CL_min, CL_max = CL[lo], CL[hi]
    spl_cl_cd = InterpolatedModel(CL[lo : hi + 1], CD[lo : hi + 1], method="bspline")
    spl_aoa_cd = InterpolatedModel(alphas, CD, method="bspline")

    cl_arr = np.atleast_1d(np.asarray(cl_query, dtype=float))
    cdp = np.empty(cl_arr.shape, dtype=float)
    for j in range(cl_arr.size):
        cl = cl_arr[j]
        if cl < CL_min:
            cdp[j] = float(spl_cl_cd(CL_min))
        elif cl <= CL_max:
            cdp[j] = float(spl_cl_cd(cl))
        else:
            alpha_stalled = (cl - CL_max) / (2 * np.pi) * 180 / np.pi + alphas[hi]
            cdp[j] = float(spl_aoa_cd(alpha_stalled))
    return cdp


def _horseshoe_geometry_cache(field_points, left, right, vortex_core_radius):
    """Precompute the trailing-direction-independent part of the horseshoe influence
    (bound leg + geometric norms), shared across all angles of attack."""
    a_x = tall(field_points[:, 0]) - wide(left[:, 0])
    a_y = tall(field_points[:, 1]) - wide(left[:, 1])
    a_z = tall(field_points[:, 2]) - wide(left[:, 2])
    b_x = tall(field_points[:, 0]) - wide(right[:, 0])
    b_y = tall(field_points[:, 1]) - wide(right[:, 1])
    b_z = tall(field_points[:, 2]) - wide(right[:, 2])

    def smoothed_inv(x):
        if vortex_core_radius != 0:
            return x / (x**2 + vortex_core_radius**2)
        return 1 / x

    a_cross_b_x = a_y * b_z - a_z * b_y
    a_cross_b_y = a_z * b_x - a_x * b_z
    a_cross_b_z = a_x * b_y - a_y * b_x
    a_dot_b = a_x * b_x + a_y * b_y + a_z * b_z

    norm_a = (a_x**2 + a_y**2 + a_z**2) ** 0.5
    norm_b = (b_x**2 + b_y**2 + b_z**2) ** 0.5
    norm_a_inv = smoothed_inv(norm_a)
    norm_b_inv = smoothed_inv(norm_b)

    term1 = (norm_a_inv + norm_b_inv) * smoothed_inv(norm_a * norm_b + a_dot_b)

    return {
        "a_x": a_x,
        "a_y": a_y,
        "a_z": a_z,
        "b_x": b_x,
        "b_y": b_y,
        "b_z": b_z,
        "norm_a": norm_a,
        "norm_b": norm_b,
        "norm_a_inv": norm_a_inv,
        "norm_b_inv": norm_b_inv,
        "bound_x": a_cross_b_x * term1,
        "bound_y": a_cross_b_y * term1,
        "bound_z": a_cross_b_z * term1,
    }


def _horseshoe_apply(cache, u_dir, vortex_core_radius):
    """Finish the horseshoe influence (per unit gamma) for a given trailing direction,
    reusing the cached bound-leg/geometry terms."""
    a_x, a_y, a_z = cache["a_x"], cache["a_y"], cache["a_z"]
    b_x, b_y, b_z = cache["b_x"], cache["b_y"], cache["b_z"]

    def smoothed_inv(x):
        if vortex_core_radius != 0:
            return x / (x**2 + vortex_core_radius**2)
        return 1 / x

    ux, uy, uz = u_dir[0], u_dir[1], u_dir[2]
    a_cross_u_x = a_y * uz - a_z * uy
    a_cross_u_y = a_z * ux - a_x * uz
    a_cross_u_z = a_x * uy - a_y * ux
    a_dot_u = a_x * ux + a_y * uy + a_z * uz

    b_cross_u_x = b_y * uz - b_z * uy
    b_cross_u_y = b_z * ux - b_x * uz
    b_cross_u_z = b_x * uy - b_y * ux
    b_dot_u = b_x * ux + b_y * uy + b_z * uz

    term2 = cache["norm_a_inv"] * smoothed_inv(cache["norm_a"] - a_dot_u)
    term3 = cache["norm_b_inv"] * smoothed_inv(cache["norm_b"] - b_dot_u)

    const = 1 / (4 * np.pi)
    u = const * (cache["bound_x"] + a_cross_u_x * term2 - b_cross_u_x * term3)
    v = const * (cache["bound_y"] + a_cross_u_y * term2 - b_cross_u_y * term3)
    w = const * (cache["bound_z"] + a_cross_u_z * term2 - b_cross_u_z * term3)
    return u, v, w


class ViscousVortexLatticeMethod(ExplicitAnalysis):
    """
    An explicit (linear) vortex-lattice-method aerodynamics analysis.

    Usage example:
        >>> analysis = asb.VortexLatticeMethod(
        >>>     airplane=my_airplane,
        >>>     op_point=asb.OperatingPoint(
        >>>         velocity=100, # m/s
        >>>         alpha=5, # deg
        >>>         beta=4, # deg
        >>>         p=0.01, # rad/sec
        >>>         q=0.02, # rad/sec
        >>>         r=0.03, # rad/sec
        >>>     )
        >>> )
        >>> aero_data = analysis.run()
        >>> analysis.draw()
    """

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: List[float] = None,
        run_symmetric_if_possible: bool = False,
        verbose: bool = False,
        spanwise_resolution: int = 10,
        spanwise_spacing_function: Callable[
            [float, float, float], np.ndarray
        ] = np.cosspace,
        chordwise_resolution: int = 10,
        chordwise_spacing_function: Callable[
            [float, float, float], np.ndarray
        ] = np.cosspace,
        vortex_core_radius: float = 1e-8,
        align_trailing_vortices_with_wind: bool = True,
        n_crit: float = 9.0,
        xtr_upper: float = 1.0,
        xtr_lower: float = 1.0,
        viscous: bool = True,
        spanwise_resample: int = None,
        spanwise_resample_clustering: float = 0.5,
    ):
        super().__init__()

        ### Set defaults
        if xyz_ref is None:
            xyz_ref = airplane.xyz_ref

        ### Initialize
        self.airplane = airplane
        self.op_point = op_point
        self.xyz_ref = xyz_ref
        self.verbose = verbose
        self.spanwise_resolution = spanwise_resolution
        self.spanwise_spacing_function = spanwise_spacing_function
        self.spanwise_resample = spanwise_resample
        self.spanwise_resample_clustering = spanwise_resample_clustering
        self.chordwise_resolution = chordwise_resolution
        self.chordwise_spacing_function = chordwise_spacing_function
        self.vortex_core_radius = vortex_core_radius
        self.align_trailing_vortices_with_wind = align_trailing_vortices_with_wind
        self.n_crit = n_crit
        self.xtr_lower = xtr_lower
        self.xtr_upper = xtr_upper
        self.viscous = viscous
        self._section_polars = None
        self._polar_meta = None
        self._hs_cache = {}
        self._geom = None

        ### Determine whether you should run the problem as symmetric
        self.run_symmetric = False
        if run_symmetric_if_possible:
            raise NotImplementedError(
                "VLM with symmetry detection not yet implemented!"
            )
            # try:
            #     self.run_symmetric = (  # Satisfies assumptions
            #             self.op_point.beta == 0 and
            #             self.op_point.p == 0 and
            #             self.op_point.r == 0 and
            #             self.airplane.is_entirely_symmetric()
            #     )
            # except RuntimeError:  # Required because beta, p, r, etc. may be non-numeric (e.g. opti variables)
            #     pass

    def __repr__(self):
        return (
            self.__class__.__name__
            + "(\n\t"
            + "\n\t".join(
                [
                    f"airplane={self.airplane}",
                    f"op_point={self.op_point}",
                    f"xyz_ref={self.xyz_ref}",
                    f"spanwise_resample={self.spanwise_resample}",
                ]
            )
            + "\n)"
        )

    def _analysis_wing(self, wing):
        """Wing actually meshed by the solver.

        - `spanwise_resample` set: that many sections resampled over the whole span along the
          curvilinear span (blend of uniform and tip-clustered sine spacing, weight
          `spanwise_resample_clustering`; PCHIP interpolation between the original xsecs), see
          `Wing.resample_sections`. `spanwise_resolution` is then ignored.
        - otherwise (default, no interpolation): the original xsecs, each section subdivided
          `spanwise_resolution` times if > 1.
        """
        if self.spanwise_resample:
            return wing.resample_sections(
                int(self.spanwise_resample),
                tip_clustering=self.spanwise_resample_clustering,
            )
        if self.spanwise_resolution > 1:
            return wing.subdivide_sections(
                ratio=self.spanwise_resolution,
                spacing_function=self.spanwise_spacing_function,
            )
        return wing

    def _section_airfoils_and_chords(self):
        """Blended airfoil + reference chord of each spanwise section, in run()'s order."""
        airfoils: List[Airfoil] = []
        chords_full = []
        for wing in self.airplane.wings:
            wing = self._analysis_wing(wing)
            for xsec_a, xsec_b in zip(wing.xsecs[:-1], wing.xsecs[1:]):
                airfoils.append(
                    xsec_a.airfoil.blend_with_another_airfoil(
                        airfoil=xsec_b.airfoil, blend_fraction=0.5
                    )
                )
            points, faces = wing.mesh_thin_surface(
                method="quad", chordwise_resolution=1, add_camber=False
            )
            fl, bl = points[faces[:, 0], :], points[faces[:, 1], :]
            br, fr = points[faces[:, 2], :], points[faces[:, 3], :]
            chord_vectors = (bl + br) / 2 - (fl + fr) / 2
            chords_full.append(np.linalg.norm(chord_vectors, axis=1))
        chords_full = np.concatenate(chords_full)
        return airfoils, chords_full[: len(airfoils)]

    def compute_polars(
        self,
        velocities: np.ndarray = None,
        alphas: np.ndarray = None,
        n_Re: int = 6,
        Re_bounds: tuple = None,
        cl_grid: np.ndarray = None,
        model_size: str = "large",
        mach: float = None,
    ):
        """Precompute a per-section CD(Re, CL) interpolant so run() needs no NeuralFoil calls.

        Section polars depend only on Reynolds number (fixed geometry), not on angle of
        attack, so precomputing once lets you sweep alpha / drive a trim loop cheaply.

        Args:
            velocities: Freestream speeds [m/s] the Re grid must cover (uses section chords).
            alphas: AoA samples [deg]. Default 100 pts over [-10, 25].
            n_Re: Reynolds grid size.
            Re_bounds: Explicit (Re_min, Re_max); overrides `velocities` if given.
            cl_grid: CL samples for the CD(Re, CL) grid. Default 80 pts over [-1.5, 2.5].
            model_size: NeuralFoil model size.
            mach: Mach for the polar; defaults to the operating point's Mach.
        """
        if alphas is None:
            alphas = np.linspace(-10, 25, num=100)
        if cl_grid is None:
            cl_grid = np.linspace(-1.5, 2.5, 80)
        if mach is None:
            mach = self.op_point.mach()

        airfoils, chords = self._section_airfoils_and_chords()

        if Re_bounds is None:
            if velocities is not None:
                velocities = np.atleast_1d(np.array(velocities, dtype=float))
                mu = self.op_point.atmosphere.dynamic_viscosity()
                rho = self.op_point.atmosphere.density()
                Re_bounds = (
                    rho * np.min(velocities) * np.min(chords) / mu,
                    rho * np.max(velocities) * np.max(chords) / mu,
                )
            else:
                Re_sections = self.op_point.reynolds(chords)
                Re_bounds = (0.4 * np.min(Re_sections), 2.0 * np.max(Re_sections))

        Re_grid = np.geomspace(Re_bounds[0], Re_bounds[1], n_Re)

        section_polars = []
        for af in airfoils:
            cdp_grid = np.empty((n_Re, len(cl_grid)))
            for k, Re in enumerate(Re_grid):
                aero = af.get_aero_from_neuralfoil(
                    alpha=alphas,
                    Re=Re,
                    mach=mach,
                    xtr_lower=self.xtr_lower,
                    xtr_upper=self.xtr_upper,
                    n_crit=self.n_crit,
                    model_size=model_size,
                )
                cdp_grid[k, :] = _cdp_from_polar(
                    alphas, aero["CL"], aero["CD"], cl_grid
                )
            section_polars.append(
                InterpolatedModel(
                    {"Re": Re_grid, "cl": cl_grid},
                    cdp_grid,
                    method="linear",
                    fill_value=None,  # linear extrapolation outside the grid
                )
            )

        self._section_polars = section_polars
        self._polar_meta = {
            "Re_grid": Re_grid,
            "cl_grid": cl_grid,
            "alphas": alphas,
            "n_sections": len(airfoils),
        }
        return section_polars

    def _evaluate_section_cdp(self, Res, local_cl):
        """Profile CD per section from the cached interpolant, else NeuralFoil on the fly."""
        n = len(local_cl)
        if self._section_polars is not None and self._polar_meta["n_sections"] == n:
            return np.array(
                [
                    float(self._section_polars[i]({"Re": Res[i], "cl": local_cl[i]}))
                    for i in range(n)
                ]
            )

        alphas = np.linspace(-10, 25, num=100)
        cdp = np.empty(n)
        for i, af in enumerate(self.airfoils):
            aero = af.get_aero_from_neuralfoil(
                alpha=alphas,
                Re=Res[i],
                mach=0.03,
                xtr_lower=self.xtr_lower,
                xtr_upper=self.xtr_upper,
                n_crit=self.n_crit,
                model_size="large",
            )
            cdp[i] = _cdp_from_polar(alphas, aero["CL"], aero["CD"], local_cl[i])[0]
        return cdp

    def _horseshoe_unit_influence(self, field_points, cache_key):
        """Induced velocity per unit gamma at `field_points` from every horseshoe, using the
        current (wind-aligned) trailing direction. Caches the alpha-independent geometry so
        an angle-of-attack sweep only recomputes the trailing-leg terms."""
        left = self.left_vortex_vertices
        right = self.right_vortex_vertices
        u_dir = (
            self.steady_freestream_direction
            if self.align_trailing_vortices_with_wind
            else np.array([1.0, 0.0, 0.0])
        )
        sig = (
            field_points.shape,
            hash(field_points.tobytes()),
            hash(left.tobytes()),
            hash(right.tobytes()),
            float(self.vortex_core_radius),
        )
        cache = self._hs_cache.get(cache_key)
        if cache is None or cache.get("sig") != sig:
            cache = _horseshoe_geometry_cache(
                field_points, left, right, self.vortex_core_radius
            )
            cache["sig"] = sig
            self._hs_cache[cache_key] = cache
        return _horseshoe_apply(cache, u_dir, self.vortex_core_radius)

    def _ensure_geometry(self):
        """Build (once) and cache all angle-of-attack-independent mesh geometry, so repeated
        run()/solve_cl() calls skip re-meshing."""
        if self._geom is None:
            front_left_vertices = []
            back_left_vertices = []
            back_right_vertices = []
            front_right_vertices = []
            is_trailing_edge = []
            airfoils: List[Airfoil] = []
            for wing in self.airplane.wings:
                wing = self._analysis_wing(wing)
                points, faces = wing.mesh_thin_surface(
                    method="quad",
                    chordwise_resolution=self.chordwise_resolution,
                    chordwise_spacing_function=self.chordwise_spacing_function,
                    add_camber=True,
                )
                front_left_vertices.append(points[faces[:, 0], :])
                back_left_vertices.append(points[faces[:, 1], :])
                back_right_vertices.append(points[faces[:, 2], :])
                front_right_vertices.append(points[faces[:, 3], :])
                is_trailing_edge.append(
                    (np.arange(len(faces)) + 1) % self.chordwise_resolution == 0
                )
                for xsec_a, xsec_b in zip(wing.xsecs[:-1], wing.xsecs[1:]):
                    airfoils.append(
                        xsec_a.airfoil.blend_with_another_airfoil(
                            airfoil=xsec_b.airfoil, blend_fraction=0.5
                        )
                    )
            front_left_vertices = np.concatenate(front_left_vertices)
            back_left_vertices = np.concatenate(back_left_vertices)
            back_right_vertices = np.concatenate(back_right_vertices)
            front_right_vertices = np.concatenate(front_right_vertices)
            is_trailing_edge = np.concatenate(is_trailing_edge)

            diag1 = front_right_vertices - back_left_vertices
            diag2 = front_left_vertices - back_right_vertices
            cross = np.cross(diag1, diag2)
            cross_norm = np.linalg.norm(cross, axis=1)
            normal_directions = cross / tall(cross_norm)
            areas = cross_norm / 2

            left_vortex_vertices = (
                0.75 * front_left_vertices + 0.25 * back_left_vertices
            )
            right_vortex_vertices = (
                0.75 * front_right_vertices + 0.25 * back_right_vertices
            )
            vortex_centers = (left_vortex_vertices + right_vortex_vertices) / 2
            vortex_bound_leg = right_vortex_vertices - left_vortex_vertices
            collocation_points = 0.5 * (
                0.25 * front_left_vertices + 0.75 * back_left_vertices
            ) + 0.5 * (0.25 * front_right_vertices + 0.75 * back_right_vertices)

            nx = self.chordwise_resolution
            ny = len(collocation_points) // nx
            ny_2 = ny // 2

            # trapezoidal geometry with only 1 panel chordwise (viscous build-up)
            vp_fl, vp_bl, vp_br, vp_fr = [], [], [], []
            for wing in self.airplane.wings:
                wing = self._analysis_wing(wing)
                points, faces = wing.mesh_thin_surface(
                    method="quad", chordwise_resolution=1, add_camber=False
                )
                vp_fl.append(points[faces[:, 0], :])
                vp_bl.append(points[faces[:, 1], :])
                vp_br.append(points[faces[:, 2], :])
                vp_fr.append(points[faces[:, 3], :])
            vp_fl = np.concatenate(vp_fl)
            vp_bl = np.concatenate(vp_bl)
            vp_br = np.concatenate(vp_br)
            vp_fr = np.concatenate(vp_fr)
            vp_left = 0.75 * vp_fl + 0.25 * vp_bl
            vp_right = 0.75 * vp_fr + 0.25 * vp_br
            vp_centers = (vp_left + vp_right) / 2
            vp_cross = np.cross(vp_fr - vp_bl, vp_fl - vp_br)
            vp_cross_norm = np.linalg.norm(vp_cross, axis=1)
            vp_normals = vp_cross / tall(vp_cross_norm)
            vp_areas = vp_cross_norm / 2
            vp_chords = np.linalg.norm(
                (vp_bl + vp_br) / 2 - (vp_fl + vp_fr) / 2, axis=1
            )
            span_centers = vp_centers[:ny_2, 1]
            span_centers_normalized = span_centers / vp_centers[ny_2 - 1, 1]
            span_edges = np.append(vp_left[:ny_2, 1], vp_right[ny_2 - 1, 1])

            self._geom = {
                "front_left_vertices": front_left_vertices,
                "back_left_vertices": back_left_vertices,
                "back_right_vertices": back_right_vertices,
                "front_right_vertices": front_right_vertices,
                "is_trailing_edge": is_trailing_edge,
                "normal_directions": normal_directions,
                "areas": areas,
                "left_vortex_vertices": left_vortex_vertices,
                "right_vortex_vertices": right_vortex_vertices,
                "vortex_centers": vortex_centers,
                "vortex_bound_leg": vortex_bound_leg,
                "collocation_points": collocation_points,
                "airfoils": airfoils,
                "nx": nx,
                "ny": ny,
                "ny_2": ny_2,
                "vp_left_vortex_vertices": vp_left,
                "vp_right_vortex_vertices": vp_right,
                "vp_vortex_centers": vp_centers,
                "vp_normal_directions": vp_normals,
                "vp_areas": vp_areas,
                "vp_chords": vp_chords,
                "span_centers": span_centers,
                "span_centers_normalized": span_centers_normalized,
                "span_edges": span_edges,
            }

        g = self._geom
        self.front_left_vertices = g["front_left_vertices"]
        self.back_left_vertices = g["back_left_vertices"]
        self.back_right_vertices = g["back_right_vertices"]
        self.front_right_vertices = g["front_right_vertices"]
        self.is_trailing_edge = g["is_trailing_edge"]
        self.normal_directions = g["normal_directions"]
        self.areas = g["areas"]
        self.left_vortex_vertices = g["left_vortex_vertices"]
        self.right_vortex_vertices = g["right_vortex_vertices"]
        self.vortex_centers = g["vortex_centers"]
        self.vortex_bound_leg = g["vortex_bound_leg"]
        self.collocation_points = g["collocation_points"]
        self.airfoils = g["airfoils"]
        return g

    def solve_cl(
        self,
        CL_target: float,
        alpha_bracket: tuple = (-10.0, 25.0),
        maxiter: int = 50,
    ) -> Dict[str, Any]:
        """Trim to a target lift coefficient by solving for angle of attack [deg].

        Reuses the cached mesh, horseshoe geometry, and section polars across iterations, so
        only the alpha-dependent solve is repeated. Sets `op_point.alpha` to the solution and
        returns the converged `run()` result dict with an added 'alpha' key.
        """
        self._ensure_geometry()

        def residual(alpha):
            self.op_point.alpha = alpha
            return self.run()["CL"] - CL_target

        sol = optimize.root_scalar(
            residual, bracket=list(alpha_bracket), method="brentq", maxiter=maxiter
        )
        self.op_point.alpha = sol.root
        result = self.run()
        result["alpha"] = sol.root
        return result

    def run(self) -> Dict[str, Any]:
        """
        Computes the aerodynamic forces.

        Returns a dictionary with keys:

            - 'F_g' : an [x, y, z] list of forces in geometry axes [N]
            - 'F_b' : an [x, y, z] list of forces in body axes [N]
            - 'F_w' : an [x, y, z] list of forces in wind axes [N]
            - 'M_g' : an [x, y, z] list of moments about geometry axes [Nm]
            - 'M_b' : an [x, y, z] list of moments about body axes [Nm]
            - 'M_w' : an [x, y, z] list of moments about wind axes [Nm]
            - 'L' : the lift force [N]. Definitionally, this is in wind axes.
            - 'Y' : the side force [N]. This is in wind axes.
            - 'D' : the drag force [N]. Definitionally, this is in wind axes.
            - 'l_b', the rolling moment, in body axes [Nm]. Positive is roll-right.
            - 'm_b', the pitching moment, in body axes [Nm]. Positive is pitch-up.
            - 'n_b', the yawing moment, in body axes [Nm]. Positive is nose-right.
            - 'CL', the lift coefficient [-]. Definitionally, this is in wind axes.
            - 'CY', the sideforce coefficient [-]. This is in wind axes.
            - 'CD', the drag coefficient [-]. Definitionally, this is in wind axes.
            - 'Cl', the rolling coefficient [-], in body axes
            - 'Cm', the pitching coefficient [-], in body axes
            - 'Cn', the yawing coefficient [-], in body axes

        Nondimensional values are nondimensionalized using reference values in the VortexLatticeMethod.airplane object.
        """

        if self.verbose:
            print("Meshing...")

        g = self._ensure_geometry()
        normal_directions = g["normal_directions"]
        collocation_points = g["collocation_points"]
        vortex_bound_leg = g["vortex_bound_leg"]
        vortex_centers = g["vortex_centers"]

        ##### Setup Operating Point
        if self.verbose:
            print("Calculating the freestream influence...")
        steady_freestream_velocity = (
            self.op_point.compute_freestream_velocity_geometry_axes()
        )  # Direction the wind is GOING TO, in geometry axes coordinates
        steady_freestream_direction = steady_freestream_velocity / np.linalg.norm(
            steady_freestream_velocity
        )
        rotation_freestream_velocities = (
            self.op_point.compute_rotation_velocity_geometry_axes(collocation_points)
        )

        freestream_velocities = np.add(
            wide(steady_freestream_velocity), rotation_freestream_velocities
        )
        # Nx3, represents the freestream velocity at each panel collocation point (c)

        freestream_influences = np.sum(
            freestream_velocities * normal_directions, axis=1
        )

        ### Save things to the instance for later access
        self.steady_freestream_velocity = steady_freestream_velocity
        self.steady_freestream_direction = steady_freestream_direction
        self.freestream_velocities = freestream_velocities

        ##### Setup Geometry
        ### Calculate AIC matrix
        if self.verbose:
            print("Calculating the collocation influence matrix...")
        u_collocations_unit, v_collocations_unit, w_collocations_unit = (
            self._horseshoe_unit_influence(collocation_points, "collocation")
        )

        AIC = (
            u_collocations_unit * tall(normal_directions[:, 0])
            + v_collocations_unit * tall(normal_directions[:, 1])
            + w_collocations_unit * tall(normal_directions[:, 2])
        )

        ##### Calculate Vortex Strengths
        if self.verbose:
            print("Calculating vortex strengths...")

        self.vortex_strengths = np.linalg.solve(AIC, -freestream_influences)

        ##### Calculate forces
        ### Calculate Near-Field Forces and Moments
        # Governing Equation: The force on a straight, small vortex filament is F = rho * cross(V, l) * gamma,
        # where rho is density, V is the velocity vector, cross() is the cross product operator,
        # l is the vector of the filament itself, and gamma is the circulation.

        if self.verbose:
            print("Calculating induced forces on each panel...")
        # Calculate the induced velocity at the center of each bound leg

        u_vc, v_vc, w_vc = self._horseshoe_unit_influence(
            self.vortex_centers, "vortex_centers"
        )
        V_induced = np.stack(
            [
                u_vc @ self.vortex_strengths,
                v_vc @ self.vortex_strengths,
                w_vc @ self.vortex_strengths,
            ],
            axis=1,
        )
        rotation_freestream_velocities = (
            self.op_point.compute_rotation_velocity_geometry_axes(self.vortex_centers)
        )
        velocities = V_induced + np.add(
            wide(self.steady_freestream_velocity), rotation_freestream_velocities
        )

        velocity_magnitudes = np.linalg.norm(velocities, axis=1)

        # Calculate forces_inviscid_geometry, the force on the ith panel. Note that this is in GEOMETRY AXES,
        # not WIND AXES or BODY AXES.
        Vi_cross_li = np.cross(velocities, vortex_bound_leg, axis=1)

        forces_inviscid_geometry = (
            self.op_point.atmosphere.density()
            * Vi_cross_li
            * tall(self.vortex_strengths)
        )

        moments_inviscid_geometry = np.cross(
            np.add(vortex_centers, -wide(np.array(self.xyz_ref))),
            forces_inviscid_geometry,
        )

        ## VISCOUS built-up
        nx = g["nx"]
        ny = g["ny"]
        ny_2 = g["ny_2"]
        left_vortex_vertices = g["vp_left_vortex_vertices"]
        right_vortex_vertices = g["vp_right_vortex_vertices"]
        vortex_centers = g["vp_vortex_centers"]
        normal_directions = g["vp_normal_directions"]
        areas = g["vp_areas"]
        chords = g["vp_chords"]
        span_centers = g["span_centers"]
        span_centers_normalized = g["span_centers_normalized"]
        span_edges = g["span_edges"]

        # local moment calculation
        cMx = np.sum(
            moments_inviscid_geometry[:, 0].reshape((ny, nx))[:ny_2, :], axis=1
        )
        cMy = np.sum(
            moments_inviscid_geometry[:, 1].reshape((ny, nx))[:ny_2, :], axis=1
        )
        cMz = np.sum(
            moments_inviscid_geometry[:, 2].reshape((ny, nx))[:ny_2, :], axis=1
        )

        ##plan normal to xyzref -wing
        normals_refxyz_wing = np.cross(
            np.add(vortex_centers, -wide(np.array(self.xyz_ref))),
            wide(np.array([1, 0, 0])),
        )[:ny_2, :]
        normals_refxyz_wing = normals_refxyz_wing / np.linalg.norm(
            normals_refxyz_wing, axis=1, keepdims=True
        )
        ##
        # local CL calculation
        cFx = np.sum(forces_inviscid_geometry[:, 0].reshape((ny, nx))[:ny_2, :], axis=1)
        cFy = np.sum(forces_inviscid_geometry[:, 1].reshape((ny, nx))[:ny_2, :], axis=1)
        cFz = np.sum(forces_inviscid_geometry[:, 2].reshape((ny, nx))[:ny_2, :], axis=1)

        freestream_lift_dir = np.cross(self.steady_freestream_direction, [0, 1, 0])
        dihedral = np.arctan(normal_directions[:ny_2, 1] / normal_directions[:ny_2, 2])
        dx = freestream_lift_dir[0]
        dz = freestream_lift_dir[2]
        local_lift = cFx * dx + cFz * dz
        local_lift_normal = np.sin(dihedral) * cFy + np.cos(dihedral) * local_lift
        # circulation distribution gamma(y)
        local_load = local_lift * chords[:ny_2] / areas[:ny_2]
        # elliptical load distribution with normalized lift
        ell_load_normalized = 4 * np.sqrt(1 - span_centers_normalized**2) / (np.pi)
        total_load = np.sum(
            local_load * (span_edges[1:] - span_edges[:-1]) / span_edges[-1]
        )
        # normalized circulation distribution
        local_load_normalized = local_load / total_load
        local_cl = local_lift_normal / (
            0.5
            * self.op_point.atmosphere.density()
            * self.op_point.velocity**2
            * areas[:ny_2]
        )
        self.local_cl = local_cl
        self.ideal_aoa = local_cl / (2 * np.pi)

        Res = self.op_point.reynolds(chords)
        n_sections = len(self.airfoils)
        if self.viscous:
            Cdps = self._evaluate_section_cdp(Res[:n_sections], self.local_cl)
        else:
            # Viscosity disabled: zero profile drag removes it from force, drag, and moment
            Cdps = np.zeros(n_sections)

        Dps = (
            2  # to account for both sides
            * Cdps
            * 0.5
            * self.op_point.atmosphere.density()
            * self.op_point.velocity**2
            * areas[:n_sections]
        )
        Fps = tall(Dps) * wide(self.steady_freestream_direction)

        Dp = np.sum(Dps)
        moments_profile_geometry = np.cross(
            np.add(vortex_centers[:ny_2, :], -wide(np.array(self.xyz_ref))), Fps
        )
        moments_total_geometry = (
            0.5 * moments_profile_geometry.copy()
        )  # half of total distribution fordistribution
        moments_total_geometry += np.column_stack((cMx, cMy, cMz))

        moment_profile_geometry = np.sum(moments_profile_geometry, axis=0)

        # Calculate total forces and moments
        force_inviscid_geometry = np.sum(forces_inviscid_geometry, axis=0)
        moment_inviscid_geometry = np.sum(moments_inviscid_geometry, axis=0)

        # # Inviscid force from geometry to body and wind axes
        force_inviscid_body = np.array(
            self.op_point.convert_axes(
                force_inviscid_geometry[0],
                force_inviscid_geometry[1],
                force_inviscid_geometry[2],
                from_axes="geometry",
                to_axes="body",
            )
        )
        force_inviscid_wind = np.array(
            self.op_point.convert_axes(
                force_inviscid_body[0],
                force_inviscid_body[1],
                force_inviscid_body[2],
                from_axes="body",
                to_axes="wind",
            )
        )

        force_profile_geometry = np.array(
            self.op_point.convert_axes(
                -Dp,
                0,
                0,
                from_axes="wind",
                to_axes="geometry",
            )
        )
        force_total_geometry = force_inviscid_geometry + force_profile_geometry

        force_total_body = np.array(
            self.op_point.convert_axes(
                force_total_geometry[0],
                force_total_geometry[1],
                force_total_geometry[2],
                from_axes="geometry",
                to_axes="body",
            )
        )
        force_total_wind = np.array(
            self.op_point.convert_axes(
                force_total_body[0],
                force_total_body[1],
                force_total_body[2],
                from_axes="body",
                to_axes="wind",
            )
        )

        moment_total_geometry = np.add(
            moment_inviscid_geometry, moment_profile_geometry
        )
        moment_total_body = np.array(
            self.op_point.convert_axes(
                moment_total_geometry[0],
                moment_total_geometry[1],
                moment_total_geometry[2],
                from_axes="geometry",
                to_axes="body",
            )
        )
        moment_total_wind = np.array(
            self.op_point.convert_axes(
                moment_total_body[0],
                moment_total_body[1],
                moment_total_body[2],
                from_axes="body",
                to_axes="wind",
            )
        )

        ### Save things to the instance for later access
        L = -force_inviscid_wind[2]
        D = -force_inviscid_wind[0] + Dp
        Di = -force_inviscid_wind[0]
        Y = force_total_wind[1]
        l_b = moment_total_body[0]
        m_b = moment_total_body[1]
        n_b = moment_total_body[2]

        # Calculate nondimensional forces
        q = self.op_point.dynamic_pressure()
        s_ref = self.airplane.s_ref
        b_ref = self.airplane.b_ref
        c_ref = self.airplane.c_ref
        self.CL = L / q / s_ref
        self.CD = D / q / s_ref
        CDi = Di / q / s_ref
        CDp = Dp / q / s_ref
        self.CY = Y / q / s_ref
        self.Cl = l_b / q / s_ref / b_ref
        self.Cm = m_b / q / s_ref / c_ref
        self.Cn = n_b / q / s_ref / b_ref

        self.CL_over_CD = np.where(self.CD == 0, 0, np.array(self.CL / self.CD))
        return {
            "span_normalized": span_centers_normalized,
            "load_ell": ell_load_normalized,  # elliptical normalized circulations
            "load_normalized": local_load_normalized,  # local normalized circulations
            "cdp": Cdps,  # local profile drag coeff
            "cl": self.local_cl,  # local lift coeff
            "moments": moments_total_geometry,
            "normals_refxyz_wing": normals_refxyz_wing,
            "load": local_load,
            "F_g": force_total_geometry,
            "F_b": force_total_body,
            "F_w": force_total_wind,
            "M_g": moment_total_geometry,
            "M_b": moment_total_body,
            "M_w": moment_total_wind,
            "L": L,
            "D": D,
            "Y": Y,
            "l_b": l_b,
            "m_b": m_b,
            "n_b": n_b,
            "CL": self.CL,
            "CD": self.CD,
            "CDi": CDi,
            "CDp": CDp,
            "CY": self.CY,
            "CL_over_CD": self.CL_over_CD,
            "Cl": self.Cl,
            "Cm": self.Cm,
            "Cn": self.Cn,
        }

    def run_with_stability_derivatives(
        self,
        alpha=True,
        beta=True,
        p=True,
        q=True,
        r=True,
    ):
        """
        Computes the aerodynamic forces and moments on the airplane, and the stability derivatives.

        Arguments essentially determine which stability derivatives are computed. If a stability derivative is not
        needed, leaving it False will speed up the computation.

        Args:

            - alpha (bool): If True, compute the stability derivatives with respect to the angle of attack (alpha).
            - beta (bool): If True, compute the stability derivatives with respect to the sideslip angle (beta).
            - p (bool): If True, compute the stability derivatives with respect to the body-axis roll rate (p).
            - q (bool): If True, compute the stability derivatives with respect to the body-axis pitch rate (q).
            - r (bool): If True, compute the stability derivatives with respect to the body-axis yaw rate (r).

        Returns: a dictionary with keys:

            - 'F_g' : an [x, y, z] list of forces in geometry axes [N]
            - 'F_b' : an [x, y, z] list of forces in body axes [N]
            - 'F_w' : an [x, y, z] list of forces in wind axes [N]
            - 'M_g' : an [x, y, z] list of moments about geometry axes [Nm]
            - 'M_b' : an [x, y, z] list of moments about body axes [Nm]
            - 'M_w' : an [x, y, z] list of moments about wind axes [Nm]
            - 'L' : the lift force [N]. Definitionally, this is in wind axes.
            - 'Y' : the side force [N]. This is in wind axes.
            - 'D' : the drag force [N]. Definitionally, this is in wind axes.
            - 'l_b', the rolling moment, in body axes [Nm]. Positive is roll-right.
            - 'm_b', the pitching moment, in body axes [Nm]. Positive is pitch-up.
            - 'n_b', the yawing moment, in body axes [Nm]. Positive is nose-right.
            - 'CL', the lift coefficient [-]. Definitionally, this is in wind axes.
            - 'CY', the sideforce coefficient [-]. This is in wind axes.
            - 'CD', the drag coefficient [-]. Definitionally, this is in wind axes.
            - 'Cl', the rolling coefficient [-], in body axes
            - 'Cm', the pitching coefficient [-], in body axes
            - 'Cn', the yawing coefficient [-], in body axes

            Along with additional keys, depending on the value of the `alpha`, `beta`, `p`, `q`, and `r` arguments. For
            example, if `alpha=True`, then the following additional keys will be present:

                - 'CLa', the lift coefficient derivative with respect to alpha [1/rad]
                - 'CDa', the drag coefficient derivative with respect to alpha [1/rad]
                - 'CYa', the sideforce coefficient derivative with respect to alpha [1/rad]
                - 'Cla', the rolling moment coefficient derivative with respect to alpha [1/rad]
                - 'Cma', the pitching moment coefficient derivative with respect to alpha [1/rad]
                - 'Cna', the yawing moment coefficient derivative with respect to alpha [1/rad]
                - 'x_np', the neutral point location in the x direction [m]

            Nondimensional values are nondimensionalized using reference values in the
            VortexLatticeMethod.airplane object.

            Data types:
                - The "L", "Y", "D", "l_b", "m_b", "n_b", "CL", "CY", "CD", "Cl", "Cm", and "Cn" keys are:

                    - floats if the OperatingPoint object is not vectorized (i.e., if all attributes of OperatingPoint
                    are floats, not arrays).

                    - arrays if the OperatingPoint object is vectorized (i.e., if any attribute of OperatingPoint is an
                    array).

                - The "F_g", "F_b", "F_w", "M_g", "M_b", and "M_w" keys are always lists, which will contain either
                floats or arrays, again depending on whether the OperatingPoint object is vectorized or not.

        """
        abbreviations = {
            "alpha": "a",
            "beta": "b",
            "p": "p",
            "q": "q",
            "r": "r",
        }
        finite_difference_amounts = {
            "alpha": 0.001,
            "beta": 0.001,
            "p": 0.001 * (2 * self.op_point.velocity) / self.airplane.b_ref,
            "q": 0.001 * (2 * self.op_point.velocity) / self.airplane.c_ref,
            "r": 0.001 * (2 * self.op_point.velocity) / self.airplane.b_ref,
        }
        scaling_factors = {
            "alpha": np.degrees(1),
            "beta": np.degrees(1),
            "p": (2 * self.op_point.velocity) / self.airplane.b_ref,
            "q": (2 * self.op_point.velocity) / self.airplane.c_ref,
            "r": (2 * self.op_point.velocity) / self.airplane.b_ref,
        }

        original_op_point = self.op_point

        # Compute the point analysis, which returns a dictionary that we will later add key:value pairs to.
        run_base = self.run()

        # Note for the loops below: here, "derivative numerator" and "... denominator" refer to the quantity being
        # differentiated and the variable of differentiation, respectively. In other words, in the expression df/dx,
        # the "numerator" is f, and the "denominator" is x. I realize that this would make a mathematician cry (as a
        # partial derivative is not a fraction), but the reality is that there seems to be no commonly-accepted name
        # for these terms. (Curiously, this contrasts with integration, where there is an "integrand" and a "variable
        # of integration".)

        for derivative_denominator in abbreviations.keys():
            if not locals()[
                derivative_denominator
            ]:  # Basically, if the parameter from the function input is not True,
                continue  # Skip this run.
                # This way, you can (optionally) speed up this routine if you only need static derivatives,
                # or longitudinal derivatives, etc.

            # These lines make a copy of the original operating point, incremented by the finite difference amount
            # along the variable defined by derivative_denominator.
            incremented_op_point = copy.copy(original_op_point)
            incremented_op_point.__setattr__(
                derivative_denominator,
                original_op_point.__getattribute__(derivative_denominator)
                + finite_difference_amounts[derivative_denominator],
            )

            vlm_incremented = copy.copy(self)
            vlm_incremented.op_point = incremented_op_point
            run_incremented = vlm_incremented.run()

            for derivative_numerator in [
                "CL",
                "CD",
                "CY",
                "Cl",
                "Cm",
                "Cn",
            ]:
                derivative_name = (
                    derivative_numerator + abbreviations[derivative_denominator]
                )  # Gives "CLa"
                run_base[derivative_name] = (
                    (  # Finite-difference out the derivatives
                        run_incremented[derivative_numerator]
                        - run_base[derivative_numerator]
                    )
                    / finite_difference_amounts[derivative_denominator]
                    * scaling_factors[derivative_denominator]
                )

            ### Try to compute and append neutral point, if possible
            if derivative_denominator == "alpha":
                run_base["x_np"] = self.xyz_ref[0] - (
                    run_base["Cma"] * (self.airplane.c_ref / run_base["CLa"])
                )
            if derivative_denominator == "beta":
                run_base["x_np_lateral"] = self.xyz_ref[0] - (
                    run_base["Cnb"] * (self.airplane.b_ref / run_base["CYb"])
                )

        return run_base

    def get_induced_velocity_at_points(
        self,
        points: np.ndarray,
    ) -> np.ndarray:
        """
        Computes the induced velocity at a set of points in the flowfield.

        Args:
            points: A Nx3 array of points that you would like to know the induced velocities at. Given in geometry axes.

        Returns: A Nx3 of the induced velocity at those points. Given in geometry axes.

        """
        u_induced, v_induced, w_induced = calculate_induced_velocity_horseshoe(
            x_field=tall(points[:, 0]),
            y_field=tall(points[:, 1]),
            z_field=tall(points[:, 2]),
            x_left=wide(self.left_vortex_vertices[:, 0]),
            y_left=wide(self.left_vortex_vertices[:, 1]),
            z_left=wide(self.left_vortex_vertices[:, 2]),
            x_right=wide(self.right_vortex_vertices[:, 0]),
            y_right=wide(self.right_vortex_vertices[:, 1]),
            z_right=wide(self.right_vortex_vertices[:, 2]),
            trailing_vortex_direction=(
                self.steady_freestream_direction
                if self.align_trailing_vortices_with_wind
                else np.array([1, 0, 0])
            ),
            gamma=wide(self.vortex_strengths),
            vortex_core_radius=self.vortex_core_radius,
        )
        u_induced = np.sum(u_induced, axis=1)
        v_induced = np.sum(v_induced, axis=1)
        w_induced = np.sum(w_induced, axis=1)

        V_induced = np.stack([u_induced, v_induced, w_induced], axis=1)

        return V_induced

    def get_velocity_at_points(self, points: np.ndarray) -> np.ndarray:
        """
        Computes the velocity at a set of points in the flowfield.

        Args:
            points: A Nx3 array of points that you would like to know the velocities at. Given in geometry axes.

        Returns: A Nx3 of the velocity at those points. Given in geometry axes.

        """
        V_induced = self.get_induced_velocity_at_points(points)

        rotation_freestream_velocities = (
            self.op_point.compute_rotation_velocity_geometry_axes(points)
        )

        freestream_velocities = np.add(
            wide(self.steady_freestream_velocity), rotation_freestream_velocities
        )

        V = V_induced + freestream_velocities
        return V

    def calculate_streamlines(
        self,
        seed_points: np.ndarray = None,
        n_steps: int = 300,
        length: float = None,
    ) -> np.ndarray:
        """
        Computes streamlines, starting at specific seed points.

        After running this function, a new instance variable `VortexLatticeFilaments.streamlines` is computed

        Uses simple forward-Euler integration with a fixed spatial stepsize (i.e., velocity vectors are normalized
        before ODE integration). After investigation, it's not worth doing fancier ODE integration methods (adaptive
        schemes, RK substepping, etc.), due to the near-singular conditions near vortex filaments.

        Args:

            seed_points: A Nx3 ndarray that contains a list of points where streamlines are started. Will be
            auto-calculated if not specified.

            n_steps: The number of individual streamline steps to trace. Minimum of 2.

            length: The approximate total length of the streamlines desired, in meters. Will be auto-calculated if
            not specified.

        Returns:
            streamlines: a 3D array with dimensions: (n_seed_points) x (3) x (n_steps).
            Consists of streamlines data.

            Result is also saved as an instance variable, VortexLatticeMethod.streamlines.

        """
        if self.verbose:
            print("Calculating streamlines...")
        if length is None:
            length = self.airplane.c_ref * 5
        if seed_points is None:
            left_TE_vertices = self.back_left_vertices[
                self.is_trailing_edge.astype(bool)
            ]
            right_TE_vertices = self.back_right_vertices[
                self.is_trailing_edge.astype(bool)
            ]
            N_streamlines_target = 200
            seed_points_per_panel = np.maximum(
                1, N_streamlines_target // len(left_TE_vertices)
            )

            nondim_node_locations = np.linspace(0, 1, seed_points_per_panel + 1)
            nondim_seed_locations = (
                nondim_node_locations[1:] + nondim_node_locations[:-1]
            ) / 2

            seed_points = np.concatenate(
                [
                    x * left_TE_vertices + (1 - x) * right_TE_vertices
                    for x in nondim_seed_locations
                ]
            )

        streamlines = np.empty((len(seed_points), 3, n_steps))
        streamlines[:, :, 0] = seed_points
        for i in range(1, n_steps):
            V = self.get_velocity_at_points(streamlines[:, :, i - 1])
            streamlines[:, :, i] = streamlines[
                :, :, i - 1
            ] + length / n_steps * V / tall(np.linalg.norm(V, axis=1))

        self.streamlines = streamlines

        if self.verbose:
            print("Streamlines calculated.")

        return streamlines

    def draw(
        self,
        c: np.ndarray = None,
        cmap: str = None,
        colorbar_label: str = None,
        show: bool = True,
        show_kwargs: Dict = None,
        draw_streamlines=True,
        recalculate_streamlines=False,
        backend: str = "pyvista",
    ):
        """
        Draws the solution. Note: Must be called on a SOLVED AeroProblem object.
        To solve an AeroProblem, use opti.solve(). To substitute a solved solution, use ap = sol(ap).
        :return:
        """
        if show_kwargs is None:
            show_kwargs = {}

        if c is None:
            c = self.vortex_strengths
            colorbar_label = "Vortex Strengths"

        if draw_streamlines:
            if (not hasattr(self, "streamlines")) or recalculate_streamlines:
                self.calculate_streamlines()

        if backend == "plotly":
            from aerosandbox.visualization.plotly_Figure3D import Figure3D

            fig = Figure3D()

            for i in range(len(self.front_left_vertices)):
                fig.add_quad(
                    points=[
                        self.front_left_vertices[i, :],
                        self.back_left_vertices[i, :],
                        self.back_right_vertices[i, :],
                        self.front_right_vertices[i, :],
                    ],
                    intensity=c[i],
                    outline=True,
                )

            if draw_streamlines:
                for i in range(self.streamlines.shape[0]):
                    fig.add_streamline(self.streamlines[i, :, :].T)

            return fig.draw(
                show=show,
                colorbar_title=colorbar_label,
                **show_kwargs,
            )

        elif backend == "pyvista":
            import pyvista as pv

            plotter = pv.Plotter()
            plotter.title = "ASB VortexLatticeMethod"
            plotter.add_axes()
            plotter.show_grid(color="gray")

            ### Draw the airplane mesh
            points = np.concatenate(
                [
                    self.front_left_vertices,
                    self.back_left_vertices,
                    self.back_right_vertices,
                    self.front_right_vertices,
                ]
            )
            N = len(self.front_left_vertices)
            range_N = np.arange(N)
            faces = tall(range_N) + wide(np.array([0, 1, 2, 3]) * N)

            mesh = pv.PolyData(
                *mesh_utils.convert_mesh_to_polydata_format(points, faces)
            )
            scalar_bar_args = {}
            if colorbar_label is not None:
                scalar_bar_args["title"] = colorbar_label
            plotter.add_mesh(
                mesh=mesh,
                scalars=c,
                show_edges=True,
                show_scalar_bar=c is not None,
                scalar_bar_args=scalar_bar_args,
                cmap=cmap,
            )

            ### Draw the streamlines
            if draw_streamlines:
                import aerosandbox.tools.pretty_plots as p

                for i in range(self.streamlines.shape[0]):
                    plotter.add_mesh(
                        pv.Spline(self.streamlines[i, :, :].T),
                        color=p.adjust_lightness("#7700FF", 1.5),
                        opacity=0.7,
                        line_width=1,
                    )

            if show:
                plotter.show(**show_kwargs)
            return plotter

        else:
            raise ValueError("Bad value of `backend`!")


if __name__ == "__main__":
    ### Import Vanilla Airplane
    import aerosandbox as asb

    from pathlib import Path

    geometry_folder = Path(__file__).parent / "test_aero_3D" / "geometries"

    import sys

    sys.path.insert(0, str(geometry_folder))

    from vanilla import airplane as vanilla

    ### Do the AVL run
    vlm = VortexLatticeMethod(
        airplane=vanilla,
        op_point=asb.OperatingPoint(
            atmosphere=asb.Atmosphere(altitude=0),
            velocity=10,
            alpha=0,
            beta=0,
            p=0,
            q=0,
            r=0,
        ),
        spanwise_resolution=12,
        chordwise_resolution=12,
    )

    res = vlm.run()

    for k, v in res.items():
        print(f"{str(k).rjust(10)} : {v}")
