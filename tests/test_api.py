from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

import grid_generator as grid_generator_package
from grid_generator import (
    ChannelGridSpec,
    IconGrid,
    IconGridOptions,
    GlobalGridSpec,
    LimitedAreaGridSpec,
    ParallelogramGridSpec,
    Region,
    TorusGridSpec,
    generate_grid,
)
from grid_generator import grid_generator as gg
from grid_generator.grid_generator import parse_grid_spec
from grid_generator.planar import RaggedOrthogonalGridSpec, StretchedTorusGridSpec


def assert_lon_lat_match_xyz(lon, lat, xyz):
    radius = np.linalg.norm(xyz, axis=1)
    expected_lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    expected_lat = np.degrees(np.arcsin(np.clip(xyz[:, 2] / radius, -1.0, 1.0)))
    assert np.allclose(lon, expected_lon)
    assert np.allclose(lat, expected_lat)


def assert_outward_cells(grid):
    vertices = grid.vertices
    triangles = vertices[grid.cells]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    centroids = triangles.sum(axis=1)
    assert np.all(np.sum(normals * centroids, axis=1) > 0.0)


def test_public_package_exports_only_supported_grid_api():
    assert grid_generator_package.__all__ == [
        "generate_grid",
        "generate_grid_to_netcdf",
        "IconGrid",
        "IconGridOptions",
        "GlobalGridSpec",
        "TorusGridSpec",
        "ChannelGridSpec",
        "ParallelogramGridSpec",
        "LimitedAreaGridSpec",
        "RegionSelectionOptions",
        "OpenBoundaryOptions",
        "Region",
    ]
    assert "write_icon_grid" not in grid_generator_package.__all__
    assert not hasattr(grid_generator_package, "write_icon_grid")
    assert not hasattr(grid_generator_package, "GeneratedGrid")
    assert not hasattr(grid_generator_package, "GridOptions")
    assert not hasattr(grid_generator_package, "GridSpec")
    assert not hasattr(grid_generator_package, "IconGridSpec")
    assert not hasattr(grid_generator_package, "LimitedAreaSpec")
    assert not hasattr(grid_generator_package, "StretchedTorusGridSpec")
    assert not hasattr(grid_generator_package, "RaggedOrthogonalGridSpec")
    assert not hasattr(grid_generator_package, "GlobalGridOptions")
    assert not hasattr(grid_generator_package, "GlobalOptimizationOptions")
    assert not hasattr(grid_generator_package, "optimize_grid")
    assert not hasattr(grid_generator_package, "check_grid")
    assert not hasattr(grid_generator_package, "CutGridSpec")
    assert grid_generator_package.IconGrid is IconGrid
    assert grid_generator_package.IconGridOptions is IconGridOptions
    assert grid_generator_package.GlobalGridSpec is GlobalGridSpec
    assert grid_generator_package.LimitedAreaGridSpec is LimitedAreaGridSpec
    assert grid_generator_package.TorusGridSpec is TorusGridSpec
    assert grid_generator_package.generate_grid is generate_grid
    assert grid_generator_package.ChannelGridSpec is ChannelGridSpec
    assert grid_generator_package.Region is Region


@pytest.mark.parametrize(
    "spec, geometry_code",
    [
        pytest.param("R1B1", 1, id="sphere"),
        pytest.param(TorusGridSpec(4, 4, 1_000.0), 2, id="torus"),
        pytest.param(
            TorusGridSpec(4, 3, 1_000.0, periodic_layout="skew"), 2, id="skew-torus"
        ),
        pytest.param(ChannelGridSpec(4, 4, 1_000.0), 3, id="channel"),
        pytest.param(ParallelogramGridSpec(4, 4, 1_000.0), 4, id="parallelogram"),
        pytest.param(
            StretchedTorusGridSpec(4, 4, 1_000.0, stretch_x=2.0), 2, id="stretched"
        ),
        pytest.param(RaggedOrthogonalGridSpec(4, 4, 1_000.0, 900.0), 4, id="ragged"),
        pytest.param(
            LimitedAreaGridSpec(
                parent="R2B1",
                region=Region.circle(lon=0.0, lat=0.0, radius_degrees=60.0),
                local_optimization_iterations=0,
            ),
            1,
            id="limited-area",
        ),
    ],
)
def test_documented_in_memory_consumer_contract(spec, geometry_code):
    grid = generate_grid(spec, radius=2.0, optimize_global=False)
    c, e, v = (grid.dims[entity] for entity in ("cell", "edge", "vertex"))
    tables = {
        "edge_of_cell": ("c2e", (c, 3), e),
        "vertex_of_cell": ("c2v", (c, 3), v),
        "neighbor_cell_index": ("c2e2c", (c, 3), c),
        "adjacent_cell_of_edge": ("e2c", (e, 2), c),
        "edge_vertices": ("e2v", (e, 2), v),
        "cells_of_vertex": ("v2c", (v, 6), c),
        "edges_of_vertex": ("v2e", (v, 6), e),
        "vertices_of_vertex": ("v2e2v", (v, 6), v),
    }
    for name, (alias, shape, bound) in tables.items():
        for values in (grid.connectivity[name], grid.neighbor_tables[alias]):
            assert values.shape == shape
            assert values.dtype == np.int32
            assert np.all((values >= -1) & (values < bound))
        np.testing.assert_array_equal(grid.connectivity[name], grid.neighbor_tables[alias])

    geometry_shapes = {
        "cell_area": (c,), "dual_area": (v,), "edgequad_area": (e,),
        "edge_length": (e,), "dual_edge_length": (e,),
        "edge_cell_distance": (e, 2), "edge_vert_distance": (e, 2),
        "orientation_of_normal": (c, 3), "edge_system_orientation": (e,),
        "edge_orientation": (v, 6),
        "edge_primal_normal_cartesian": (e, 3),
        "edge_dual_normal_cartesian": (e, 3),
        "zonal_normal_primal_edge": (e,), "meridional_normal_primal_edge": (e,),
        "zonal_normal_dual_edge": (e,), "meridional_normal_dual_edge": (e,),
    }
    orientations = {"orientation_of_normal", "edge_system_orientation", "edge_orientation"}
    for name, shape in geometry_shapes.items():
        values = grid.geometry[name]
        assert values.shape == shape
        assert values.dtype == (np.int32 if name in orientations else np.float64)
        assert np.isfinite(values).all()
    np.testing.assert_array_equal(
        grid.geometry["edge_orientation"][grid.neighbor_tables["v2e"] == -1], 0
    )

    for xyz_name, lon_name, lat_name, count in (
        ("vertices", "vertex_lon", "vertex_lat", v),
        ("cell_center_xyz", "lon", "lat", c),
        ("edge_center_xyz", "edge_lon", "edge_lat", e),
    ):
        xyz = getattr(grid, xyz_name)
        assert xyz.shape == (count, 3)
        assert xyz.dtype == np.float64
        for name in (lon_name, lat_name):
            assert getattr(grid, name).shape == (count,)
            assert getattr(grid, name).dtype == np.float64
        if geometry_code == 1:
            np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 2.0)
            assert_lon_lat_match_xyz(getattr(grid, lon_name), getattr(grid, lat_name), xyz)

    for suffix, count, width in (("c", c, 14), ("e", e, 24), ("v", v, 13)):
        controls = grid.refinement[f"refin_{suffix}_ctrl"]
        assert controls.shape == (count,)
        assert controls.dtype == np.int32
        for prefix in ("start", "end"):
            intervals = grid.refinement[f"{prefix}_idx_{suffix}"]
            assert intervals.shape == (1, width)
            assert intervals.dtype == np.int32
    for name, count in (
        ("parent_cell_index", c), ("parent_edge_index", e), ("parent_vertex_index", v),
        ("parent_cell_type", c), ("edge_parent_type", e),
    ):
        assert grid.refinement[name].shape == (count,)
        assert grid.refinement[name].dtype == np.int32
    if spec == "R1B1":
        # Negative bisection provenance identifies parent edges, not missing data.
        assert np.any(grid.refinement["parent_vertex_index"] < 0)
        assert np.any(grid.neighbor_tables["v2e"] == -1)

    for name in ("uuidOfHGrid", "uuidOfParHGrid"):
        assert isinstance(grid.metadata[name], str)
    for name in ("grid_geometry", "grid_root", "grid_level"):
        assert isinstance(grid.metadata[name], (int, np.integer))
    assert grid.metadata["grid_geometry"] == geometry_code
    assert grid.metadata["sphere_radius"] == grid.options.sphere_radius
    if geometry_code != 1:
        assert grid.metadata["grid_root"] == grid.metadata["grid_level"] == 0
        assert grid.metadata["domain_length"] == spec.domain_length
        assert grid.metadata["domain_height"] == spec.domain_height


def test_parse_grid_spec_normalizes_supported_names_and_expected_counts():
    assert parse_grid_spec("R01B01").name == "R01B01"
    assert parse_grid_spec("R1B1").name == "R01B01"
    assert parse_grid_spec("R2B6").name == "R02B06"
    assert parse_grid_spec(" r02b03 ").name == "R02B03"

    spec = parse_grid_spec("R02B03")

    assert isinstance(spec, GlobalGridSpec)
    assert spec.root == 2
    assert spec.bisections == 3
    assert spec.frequency == 16
    assert spec.expected_cells == 5120
    assert spec.expected_edges == 7680
    assert spec.expected_vertices == 2562


def test_global_grid_spec_derives_frequency_and_name():
    spec = GlobalGridSpec(root=2, bisections=3)

    assert spec.frequency == 16
    assert spec.name == "R02B03"
    assert generate_grid(spec).dims["cell"] == 5120


def test_global_grid_spec_normalizes_or_rejects_custom_name():
    spec = GlobalGridSpec(root=2, bisections=3, name=" r2b3 ")

    assert spec.name == "R02B03"
    assert gg.grid_uuid(spec.name) == gg.grid_uuid("R02B03")
    assert GlobalGridSpec(root=2, bisections=6, name="r2b6").name == "R02B06"

    with pytest.raises(ValueError, match="name must match"):
        GlobalGridSpec(root=2, bisections=3, name="R01B00")
    with pytest.raises(ValueError, match=r"form R<n>B<k>"):
        GlobalGridSpec(root=1, bisections=0, name="custom")


def test_global_grid_spec_rejects_inconsistent_frequency():
    with pytest.raises(ValueError, match=r"frequency must equal root \* 2\*\*bisections"):
        GlobalGridSpec(root=2, bisections=3, frequency=15)


@pytest.mark.parametrize(
    "grid_name",
    [None, "", "foo", "R00B01", "R01", "01B01", "R01B-1", "R1.0B1"],
)
def test_parse_grid_spec_rejects_invalid_names(grid_name):
    with pytest.raises((TypeError, ValueError)):
        parse_grid_spec(grid_name)


def test_parse_grid_spec_negative_bisection_defensive_guard(monkeypatch):
    class FakeMatch:
        def group(self, index):
            return {1: "1", 2: "-1"}[index]

    class FakeRegex:
        def fullmatch(self, value):
            assert value == "R01B-1"
            return FakeMatch()

    monkeypatch.setattr(gg, "GRID_NAME_RE", FakeRegex())

    with pytest.raises(ValueError, match="bisections must be non-negative"):
        parse_grid_spec("R01B-1")


def test_generate_grid_accepts_all_public_grid_specs():
    global_grid = generate_grid(parse_grid_spec("R01B00"))
    torus_grid = generate_grid(TorusGridSpec(nx=4, ny=4, edge_length=1.0))
    stretched_grid = generate_grid(StretchedTorusGridSpec(nx=4, ny=4, edge_length=1.0))
    channel_grid = generate_grid(ChannelGridSpec(nx=3, ny=2, edge_length=1.0))
    parallelogram_grid = generate_grid(ParallelogramGridSpec(nx=3, ny=2, edge_length=1.0))
    ragged_grid = generate_grid(RaggedOrthogonalGridSpec(nx=3, ny=2, dx=1.0, dy=1.0))
    limited_area_grid = generate_grid(
        LimitedAreaGridSpec(
            parent="R02B01",
            region=Region.lonlat_box(
                lon_min=-30.0,
                lon_max=30.0,
                lat_min=-30.0,
                lat_max=30.0,
            ),
            boundary_depth=1,
        ),
        options={"max_cells": None},
    )

    assert global_grid.metadata["grid_geometry"] == 1
    assert torus_grid.metadata["grid_geometry"] == 2
    assert stretched_grid.metadata["grid_geometry"] == 2
    assert channel_grid.metadata["grid_geometry"] == 3
    assert parallelogram_grid.metadata["grid_geometry"] == 4
    assert ragged_grid.metadata["grid_geometry"] == 4
    assert limited_area_grid.metadata["grid_geometry"] == 1
    assert limited_area_grid.metadata["open_boundary"] == 1


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        (object(), TypeError, "options must be"),
        ({"unknown": 1}, TypeError, "unknown grid option"),
        ({"radius": 0.0}, ValueError, "radius must be positive"),
        ({"radius": -1.0}, ValueError, "radius must be positive"),
        ({"radius": math.nan}, ValueError, "radius must be finite"),
        ({"radius": math.inf}, ValueError, "radius must be finite"),
        ({"sphere_radius": 0.0}, ValueError, "sphere_radius must be positive"),
        ({"sphere_radius": math.nan}, ValueError, "sphere_radius must be finite"),
        ({"sphere_radius": math.inf}, ValueError, "sphere_radius must be finite"),
        ({"max_cells": 3.14}, TypeError, "max_cells"),
        ({"max_cells": "100"}, TypeError, "max_cells"),
        ({"max_cells": 0}, ValueError, "max_cells must be positive"),
        ({"optimize_global": 1}, TypeError, "optimize_global"),
        ({"spring_beta": 0.0}, ValueError, "beta_spring"),
        (
            {"north_pole_lon": math.inf},
            ValueError,
            "north_pole_lon",
        ),
        (
            {"rotation_angle_degrees": "0.05"},
            TypeError,
            "rotation_angle_degrees",
        ),
        ({"accelerator": 1}, TypeError, "accelerator"),
        ({"accelerator": "fast"}, ValueError, "accelerator"),
        ({"spring_iterations": -1}, ValueError, "maxit"),
        ({"spring_iterations": 3.14}, TypeError, "maxit"),
        ({"indexing": "fast"}, ValueError, "indexing_algorithm"),
    ],
)
def test_generate_grid_rejects_invalid_options(options, error, message):
    with pytest.raises(error, match=message):
        generate_grid("R01B00", options=options)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"sphere_radius": 0.0}, ValueError, "sphere_radius must be positive"),
        ({"sphere_radius": math.nan}, ValueError, "sphere_radius must be finite"),
        ({"sphere_radius": math.inf}, ValueError, "sphere_radius must be finite"),
        ({"options": {"north_pole_lat": math.inf}}, ValueError, "north_pole_lat"),
        (
            {"options": {"rotation_angle_degrees": "0.05"}},
            TypeError,
            "rotation_angle_degrees",
        ),
        ({"options": {"optimize_global": 1}}, TypeError, "optimize_global"),
    ],
)
def test_grid_uuid_rejects_invalid_numeric_inputs(kwargs, error, message):
    with pytest.raises(error, match=message):
        gg.grid_uuid("R01B00", **kwargs)


@pytest.mark.parametrize("grid_name", ["R01B00", "R02B00", "R03B00", "R04B00"])
def test_grid_uuid_matches_generated_grid_for_all_root_subdivisions(grid_name):
    options = {"sphere_radius": 9.0, "optimize_global": False}
    grid = generate_grid(grid_name, options=options)

    assert gg.grid_uuid(grid_name, options=options) == grid.metadata["uuidOfHGrid"]


def test_grid_uuid_explicit_sphere_radius_overrides_options():
    options = {"sphere_radius": 8.0, "optimize_global": False}
    expected = generate_grid(
        "R03B00",
        options=options,
        sphere_radius=9.0,
    ).metadata["uuidOfHGrid"]

    assert gg.grid_uuid("R03B00", options=options, sphere_radius=9.0) == expected


@pytest.mark.parametrize(
    ("grid_name", "cells", "edges", "vertices"),
    [
        ("R01B00", 20, 30, 12),
        ("R01B01", 80, 120, 42),
        ("R02B02", 1280, 1920, 642),
    ],
)
def test_known_grid_dimensions(grid_name, cells, edges, vertices):
    grid = generate_grid(grid_name)

    assert grid.dims == {"cell": cells, "vertex": vertices, "edge": edges}
    assert grid.cells.shape == (cells, 3)
    assert grid.edges.shape == (edges, 2)
    assert grid.vertices.shape == (vertices, 3)
    assert grid.cell_edges.shape == (cells, 3)
    assert grid.edge_cells.shape == (edges, 2)


def test_icon_grid_options_instance_produces_complete_grid():
    options = IconGridOptions(max_cells=None, radius=3.0, sphere_radius=4.0)
    grid = generate_grid("R01B01", options=options)
    grid_dict = grid.to_dict()
    dataset = grid.to_xarray()

    assert grid.options is options
    assert grid.dims == {"cell": 80, "vertex": 42, "edge": 120}
    assert grid.edges.shape == (120, 2)
    assert grid.cell_edges.shape == (80, 3)
    assert grid.edge_cells.shape == (120, 2)
    assert grid.edge_center_xyz.shape == (120, 3)
    assert grid.edge_lon.shape == (120,)
    assert grid.edge_lat.shape == (120,)
    assert grid.icon_connectivity
    assert grid.connectivity
    assert grid.neighbor_tables
    assert grid.geometry
    assert grid.refinement
    assert grid.metadata["grid_root"] == 1
    assert grid.metadata["sphere_radius"] == 4.0
    assert "mean_cell_area" in grid.metadata
    assert "edges" in grid_dict
    assert dataset.sizes["edge"] == 120
    assert dataset.attrs["name"] == "R01B01"
    assert dataset.attrs["radius"] == 3.0
    assert dataset.sizes["cell"] == 80
    assert dataset.sizes["vertex"] == 42


def test_generate_grid_accepts_keyword_option_overrides():
    mapping_grid = generate_grid("R01B01", options={"sphere_radius": 2.0})
    keyword_grid = generate_grid("R01B01", sphere_radius=2.0)
    overridden_grid = generate_grid(
        "R01B01",
        options=IconGridOptions(max_cells=1, sphere_radius=2.0),
        max_cells=None,
        sphere_radius=3.0,
    )

    assert keyword_grid.options.sphere_radius == 2.0
    assert np.array_equal(mapping_grid.cells, keyword_grid.cells)
    assert overridden_grid.options.max_cells is None
    assert overridden_grid.options.sphere_radius == 3.0
    with pytest.raises(TypeError, match="unexpected keyword"):
        generate_grid("R01B00", not_an_option=True)


@pytest.mark.parametrize(
    "call_kwargs",
    [
        {"options": {"optimize_global": True}},
        {"optimize_global": True},
        {"options": IconGridOptions(optimize_global=True)},
    ],
)
def test_planar_specs_reject_explicit_global_optimization(call_kwargs):
    with pytest.raises(ValueError, match="only supported for global grids"):
        generate_grid(TorusGridSpec(nx=4, ny=4, edge_length=1.0), **call_kwargs)


@pytest.mark.parametrize(
    "call_kwargs",
    [
        {},
        {"options": {"optimize_global": False}},
        {"optimize_global": False},
        {"options": IconGridOptions(optimize_global=False)},
    ],
)
def test_planar_specs_accept_absent_or_disabled_global_optimization(call_kwargs):
    grid = generate_grid(TorusGridSpec(nx=4, ny=4, edge_length=1.0), **call_kwargs)

    assert grid.metadata["grid_geometry"] == 2
    assert grid.options.optimize_global is False


def test_generate_grid_signature_exposes_common_option_keywords():
    signature = inspect.signature(generate_grid)

    assert list(signature.parameters) == [
        "spec",
        "options",
        "max_cells",
        "accelerator",
        "radius",
        "sphere_radius",
        "optimize_global",
        "spring_beta",
        "spring_iterations",
        "fixed_boundary",
        "north_pole_lon",
        "north_pole_lat",
        "rotation_angle_degrees",
        "indexing",
        "centre",
        "subcentre",
        "number_of_grid_used",
    ]
    for name in list(signature.parameters)[2:]:
        assert signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_icon_grid_core_geometry_arrays_are_consistent():
    radius = 6.0
    grid = generate_grid(
        "R01B01",
        options={"radius": radius},
    )

    vertex_radius = np.linalg.norm(grid.vertices, axis=1)
    center_radius = np.linalg.norm(grid.cell_center_xyz, axis=1)
    edge_center_radius = np.linalg.norm(grid.edge_center_xyz, axis=1)

    assert grid.name == "R01B01"
    assert grid.spec.name == grid.name
    assert np.allclose(vertex_radius, radius)
    assert np.allclose(center_radius, radius)
    assert np.allclose(edge_center_radius, radius)
    assert_lon_lat_match_xyz(grid.lon, grid.lat, grid.cell_center_xyz)
    assert_lon_lat_match_xyz(grid.vertex_lon, grid.vertex_lat, grid.vertices)
    assert_lon_lat_match_xyz(grid.edge_lon, grid.edge_lat, grid.edge_center_xyz)
    assert np.array_equal(grid.cell_vertex_lon, grid.vertex_lon[grid.cells])
    assert np.array_equal(grid.cell_vertex_lat, grid.vertex_lat[grid.cells])
    assert np.all((-180.0 <= grid.lon) & (grid.lon <= 180.0))
    assert np.all((-90.0 <= grid.lat) & (grid.lat <= 90.0))
    assert np.all((-180.0 <= grid.vertex_lon) & (grid.vertex_lon <= 180.0))
    assert np.all((-90.0 <= grid.vertex_lat) & (grid.vertex_lat <= 90.0))
    assert np.all((-180.0 <= grid.edge_lon) & (grid.edge_lon <= 180.0))
    assert np.all((-90.0 <= grid.edge_lat) & (grid.edge_lat <= 90.0))
    assert_outward_cells(grid)


def test_to_dict_contains_all_icon_grid_arrays_and_reuses_objects():
    grid = generate_grid("R01B00")
    data = grid.to_dict()

    assert data["name"] == "R01B00"
    assert data["kind"] == "R01B00"
    assert data["spec"] is grid.spec
    assert data["dims"] == grid.dims
    for key in [
        "vertices",
        "cells",
        "lon",
        "lat",
        "vertex_lon",
        "vertex_lat",
        "cell_center_xyz",
        "cell_vertex_lon",
        "cell_vertex_lat",
        "edges",
        "cell_edges",
        "edge_cells",
        "edge_center_xyz",
        "edge_lon",
        "edge_lat",
    ]:
        assert data[key] is getattr(grid, key)
    assert data["connectivity"] is grid.connectivity
    assert data["neighbor_tables"] is grid.neighbor_tables
    assert data["geometry"] is grid.geometry
    assert data["refinement"] is grid.refinement
    assert data["metadata"] is grid.metadata


def test_to_xarray_contains_coordinates_data_variables_and_attrs():
    grid = generate_grid("R01B00", options={"radius": 7.0})
    dataset = grid.to_xarray()

    assert {
        "vertex": 12,
        "xyz": 3,
        "cell": 20,
        "cell_vertex": 3,
        "edge": 30,
        "edge_vertex": 2,
        "edge_cell": 2,
        "vertex_neighbor": 6,
        "max_chdom": 1,
        "cell_grf": 14,
        "edge_grf": 24,
        "vert_grf": 13,
    }.items() <= dataset.sizes.items()
    assert dataset.attrs["name"] == "R01B00"
    assert dataset.attrs["root"] == 1
    assert dataset.attrs["bisections"] == 0
    assert dataset.attrs["frequency"] == 1
    assert dataset.attrs["radius"] == 7.0
    assert dataset.attrs["sphere_radius"] == grid.options.sphere_radius
    assert dataset.attrs["uuidOfHGrid"] == grid.metadata["uuidOfHGrid"]
    assert np.array_equal(dataset["xyz"].values, np.array(["x", "y", "z"]))
    assert np.array_equal(dataset["cell_vertex"].values, np.array([0, 1, 2], dtype=np.int32))
    assert np.array_equal(dataset["edge_vertex"].values, np.array([0, 1], dtype=np.int32))
    assert np.array_equal(dataset["edge_cell"].values, np.array([0, 1], dtype=np.int32))
    assert np.array_equal(dataset["vertices"].values, grid.vertices)
    assert np.array_equal(dataset["cells"].values, grid.cells)
    assert np.array_equal(dataset["edges"].values, grid.edges)
    assert np.array_equal(dataset["edge_center_xyz"].values, grid.edge_center_xyz)
    assert np.array_equal(dataset["edge_lon"].values, grid.edge_lon)
    assert np.array_equal(dataset["edge_lat"].values, grid.edge_lat)
    for name in (
        "cell_area",
        "edge_length",
        "edge_primal_normal_cartesian",
        "neighbor_cell_index",
        "parent_cell_index",
    ):
        assert name in dataset
    assert dataset["cell_area"].attrs["units"] == "m2"
    assert dataset["edge_length"].attrs["units"] == "m"
    assert dataset["lon"].attrs["units"] == "degrees_east"
    assert dataset["cells"].attrs["start_index"] == 0
    assert dataset["edge_cells"].attrs == {
        "start_index": 0,
        "missing_value": -1,
    }
    assert dataset["neighbor_cell_index"].attrs == {
        "start_index": 0,
        "missing_value": -1,
    }
    assert dataset["parent_cell_index"].attrs == {
        "start_index": 1,
        "missing_value": 0,
    }


def test_safety_cap_fails_clearly_and_can_be_changed_or_disabled():
    with pytest.raises(ValueError, match="exceeding max_cells"):
        generate_grid("R02B02", options={"max_cells": 10})

    assert generate_grid("R02B02", options={"max_cells": 2_000}).dims["cell"] == 1280
    assert IconGridOptions().max_cells == 2_000_000
    assert generate_grid("R01B01", options={"max_cells": None}).dims["cell"] == 80


def test_global_grid_generation_rejects_int32_index_overflow():
    with pytest.raises(ValueError, match="int32 index limit"):
        generate_grid("R02B13", options={"max_cells": None})


def test_r2b12_is_the_last_int32_addressable_global_grid():
    from grid_generator.grid_generator import GlobalGridSpec, IconGridOptions
    from grid_generator._validation import validate_grid_options

    spec = GlobalGridSpec(root=2, bisections=12)
    assert spec.expected_cells == 1_342_177_280
    assert spec.expected_edges == 2_013_265_920
    assert spec.expected_vertices == 671_088_642
    validate_grid_options(spec, IconGridOptions(max_cells=None))
    assert spec.expected_edges + 1 <= np.iinfo(np.int32).max
