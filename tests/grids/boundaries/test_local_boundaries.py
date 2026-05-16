"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numpy as np
import pytest

from pde import (
    CartesianGrid,
    DiffusionPDE,
    PolarSymGrid,
    ScalarField,
    UnitGrid,
    get_backend,
)
from pde.grids._mesh import GridMesh
from pde.grids.boundaries.local import (
    _MPIBC,
    BCBase,
    BCDataError,
    ExpressionValueBC,
    _get_arr_1d,
    registered_boundary_condition_classes,
    registered_boundary_condition_names,
)


def test_get_arr_1d():
    """Test the _get_arr_1d function."""
    # 1d
    a = np.arange(3)
    arr_1d, i, bc_idx = _get_arr_1d(a, [1], 0)
    assert i == 1
    assert bc_idx == (...,)
    np.testing.assert_equal(arr_1d, a)

    # 2d
    a = np.arange(4).reshape(2, 2)
    arr_1d, i, bc_idx = _get_arr_1d(a, [0, 0], 0)
    assert i == 0
    assert bc_idx == (..., 0)
    np.testing.assert_equal(arr_1d, a[:, 0])

    arr_1d, i, bc_idx = _get_arr_1d(a, [1, 1], 1)
    assert i == 1
    assert bc_idx == (..., 1)
    np.testing.assert_equal(arr_1d, a[1, :])

    # 3d
    a = np.arange(8).reshape(2, 2, 2)
    arr_1d, i, bc_idx = _get_arr_1d(a, [0, 0, 0], 0)
    assert i == 0
    assert bc_idx == (..., 0, 0)
    np.testing.assert_equal(arr_1d, a[:, 0, 0])

    arr_1d, i, bc_idx = _get_arr_1d(a, [1, 1, 0], 1)
    assert i == 1
    assert bc_idx == (..., 1, 0)
    np.testing.assert_equal(arr_1d, a[1, :, 0])

    arr_1d, i, bc_idx = _get_arr_1d(a, [1, 1, 0], 2)
    assert i == 0
    assert bc_idx == (..., 1, 1)
    np.testing.assert_equal(arr_1d, a[1, 1, :])


def test_match_data_shape():
    """Test `_match_data_shape` method."""
    grid = UnitGrid([3, 3])
    bc = BCBase.from_data(grid, 0, upper=False, rank=1, data="value")
    assert bc._match_data_shape(1).shape == (1, 1)
    assert bc._match_data_shape([1]).shape == (1, 1)
    assert bc._match_data_shape([[1]]).shape == (1, 1)
    assert bc._match_data_shape([1, 2]).shape == (2, 1)  # interpret as vector
    assert bc._match_data_shape([1, 2, 3]).shape == (1, 3)  # interpret as spatial
    assert bc._match_data_shape(np.ones((2, 3))).shape == (2, 3)  # interpret fully
    with pytest.raises(RuntimeError):
        bc._match_data_shape([[1, 2]])  # wrong spatial axis
    with pytest.raises(RuntimeError):
        bc._match_data_shape([[1], [2], [3]])  # wrong vector dim


def test_individual_boundaries():
    """Test setting individual boundaries."""
    g = UnitGrid([2])
    for data in [
        "value",
        {"value": 1},
        {"type": "value", "value": 1},
        "derivative",
        {"derivative": 1},
        {"type": "derivative", "value": 1},
        {"mixed": 1},
        {"type": "mixed", "value": 1},
        "extrapolate",
    ]:
        bc = BCBase.from_data(g, 0, upper=True, data=data, rank=0)

        assert isinstance(str(bc), str)
        assert isinstance(repr(bc), str)
        assert "field" in bc.get_mathematical_representation("field")
        assert bc.rank == 0
        assert bc.homogeneous
        bc.check_value_rank(0)
        with pytest.raises(RuntimeError):
            bc.check_value_rank(1)

        for bc_copy in [BCBase.from_data(g, 0, upper=True, data=bc, rank=0), bc.copy()]:
            assert bc == bc_copy


def test_individual_boundaries_multidimensional():
    """Test setting individual boundaries in 2d."""
    g2 = UnitGrid([2, 3])
    bc = BCBase.from_data(g2, 0, True, {"type": "value", "value": [1, 2]}, rank=1)

    assert isinstance(str(bc), str)
    assert isinstance(repr(bc), str)
    assert "field" in bc.get_mathematical_representation("field")
    assert bc.rank == 1
    assert bc.homogeneous
    assert bc.axis_coord == 2
    bc.check_value_rank(1)
    with pytest.raises(RuntimeError):
        bc.check_value_rank(0)

    for bc_copy in [BCBase.from_data(g2, 0, upper=True, data=bc, rank=1), bc.copy()]:
        assert bc == bc_copy


def test_virtual_points():
    """Test the calculation of virtual points."""
    g = UnitGrid([2])
    data = np.array([1, 2])

    # test constant boundary conditions
    bc = BCBase.from_data(g, 0, False, {"type": "value", "value": 1})
    assert bc.get_virtual_point(data) == pytest.approx(1)
    assert not bc.value_is_linked
    bc = BCBase.from_data(g, 0, True, {"type": "value", "value": 1})
    assert bc.get_virtual_point(data) == pytest.approx(0)
    assert not bc.value_is_linked

    # test derivative boundary conditions (wrt to outwards derivative)
    for up, b, val in [
        (False, {"type": "derivative", "value": -1}, 0),
        (True, {"type": "derivative", "value": 1}, 3),
        (False, "extrapolate", 0),
        (True, "extrapolate", 3),
        (False, {"type": "mixed", "value": 4, "const": 1}, 0),
        (True, {"type": "mixed", "value": 2, "const": 4}, 2),
    ]:
        bc = BCBase.from_data(g, 0, up, b)
        assert bc.upper == up
        assert bc.get_virtual_point(data) == pytest.approx(val)
        assert not bc.value_is_linked

    # test curvature for y = 4 * x**2
    data = np.array([1, 9])
    bc = BCBase.from_data(g, 0, False, {"type": "curvature", "value": 8})
    assert bc.get_virtual_point(data) == pytest.approx(1)
    assert not bc.value_is_linked
    bc = BCBase.from_data(g, 0, True, {"type": "curvature", "value": 8})
    assert bc.get_virtual_point(data) == pytest.approx(25)
    assert not bc.value_is_linked


@pytest.mark.parametrize("upper", [False, True])
def test_virtual_points_linked_data(upper):
    """Test the calculation of virtual points with linked_data."""
    g = UnitGrid([2, 2])
    point = (1, 1) if upper else (0, 0)
    data = np.zeros(g.shape)

    # test constant boundary conditions
    bc_data = np.array([1, 1])
    bc = BCBase.from_data(g, 0, upper, {"type": "value", "value": bc_data})
    assert not bc.value_is_linked
    bc.link_value(bc_data)
    assert bc.value_is_linked
    bc_data[:] = 3
    assert bc.get_virtual_point(data, point) == pytest.approx(6)

    # test derivative boundary conditions (wrt to outwards derivative)
    bc = BCBase.from_data(g, 0, upper, {"type": "derivative", "value": bc_data})
    assert not bc.value_is_linked
    bc.link_value(bc_data)
    assert bc.value_is_linked
    bc_data[:] = 4
    assert bc.get_virtual_point(data, point) == pytest.approx(4)

    # test derivative boundary conditions (wrt to outwards derivative)
    bc = BCBase.from_data(g, 0, upper, {"type": "mixed", "value": bc_data, "const": 3})
    assert not bc.value_is_linked
    bc.link_value(bc_data)
    assert bc.value_is_linked
    bc_data[:] = 4
    assert bc.get_virtual_point(data, point) == pytest.approx(1)


def test_mixed_condition():
    """Test the calculation of virtual points."""
    g = UnitGrid([2])
    data = np.array([1, 2])

    for upper in [True, False]:
        bc1 = BCBase.from_data(g, 0, upper, {"type": "mixed", "value": 0, "const": 2})
        bc2 = BCBase.from_data(g, 0, upper, {"derivative": 2})
        assert bc1.get_virtual_point(data) == pytest.approx(bc2.get_virtual_point(data))

    bc = BCBase.from_data(g, 0, False, {"type": "mixed", "value": np.inf})
    assert bc.get_virtual_point(data) == pytest.approx(-1)
    bc = BCBase.from_data(g, 0, True, {"type": "mixed", "value": np.inf})
    assert bc.get_virtual_point(data) == pytest.approx(-2)

    g = UnitGrid([2, 2])
    data = np.ones(g.shape)
    bc = BCBase.from_data(
        g, 0, False, {"type": "mixed", "value": [1, 2], "const": [3, 4]}
    )
    assert bc.get_virtual_point(data, (0, 0)) == pytest.approx(2 + 1 / 3)
    assert bc.get_virtual_point(data, (0, 1)) == pytest.approx(2)


def test_inhomogeneous_bcs_1d():
    """Test inhomogeneous boundary conditions in 1d grids."""
    g = UnitGrid([2])
    data = np.ones((2,))  # field is 1 everywhere

    # first order bc
    bc_x = BCBase.from_data(g, 0, True, {"value": "x**2"})
    assert isinstance(str(bc_x), str)
    assert bc_x.rank == 0
    assert bc_x.axis_coord == 2
    assert bc_x.get_virtual_point(data, (1,)) == pytest.approx(7.0)

    # test lower bc
    bc_x = BCBase.from_data(g, 0, False, {"value": "x**2"})
    assert bc_x.rank == 0
    assert bc_x.axis_coord == 0
    assert bc_x.get_virtual_point(data, (0,)) == pytest.approx(-1.0)


def test_inhomogeneous_bcs_2d():
    """Test inhomogeneous boundary conditions in 2d grids."""
    g = UnitGrid([2, 2])
    data = np.ones((2, 2))

    # first order bc
    bc_x = BCBase.from_data(g, 0, True, {"value": "y"})
    assert isinstance(str(bc_x), str)
    assert bc_x.rank == 0
    assert bc_x.axis_coord == 2
    assert bc_x.get_virtual_point(data, (1, 0)) == pytest.approx(0)
    assert bc_x.get_virtual_point(data, (1, 1)) == pytest.approx(2)

    # second order bc
    bc_x = BCBase.from_data(g, 0, True, {"curvature": "y"})
    assert isinstance(str(bc_x), str)
    assert bc_x.rank == 0
    assert bc_x.axis_coord == 2
    assert bc_x.get_virtual_point(data, (1, 0)) == pytest.approx(1.5)
    assert bc_x.get_virtual_point(data, (1, 1)) == pytest.approx(2.5)

    # test lower bc
    bc_x = BCBase.from_data(g, 0, False, {"curvature": "y"})
    assert bc_x.axis_coord == 0


@pytest.mark.slow
@pytest.mark.parametrize("expr", ["1", "x + y**2"])
def test_expression_bc_setting_value(expr, rng):
    """Test boundary conditions that use an expression."""
    grid = CartesianGrid([[0, 1], [0, 1]], 4)

    if expr == "1":

        def func(adjacent_value, dx, x, y, t):
            return 1

    elif expr == "x + y**2":

        def func(adjacent_value, dx, x, y, t):
            return x + y**2

    bc1 = grid.get_boundary_conditions({"value": expr})
    bc2 = grid.get_boundary_conditions({"value_expression": expr})
    bc3 = grid.get_boundary_conditions({"value_expression": func})
    bc4 = grid.get_boundary_conditions({"virtual_point": f"2 * ({expr}) - value"})
    bcs = [bc1, bc2, bc3, bc4]

    field = ScalarField.random_uniform(grid, rng=rng)
    f_ref = field.copy()
    f_ref.set_ghost_cells(bc1)

    for bc in bcs:
        f1 = field.copy()
        f1.set_ghost_cells(bc)
        np.testing.assert_almost_equal(f_ref._data_full, f1._data_full)

        f2 = field.copy()
        get_backend("numba").make_ghost_cell_setter(bc)(f2._data_full)
        np.testing.assert_almost_equal(f_ref._data_full, f2._data_full)


@pytest.mark.parametrize("expr", ["1", "x + y**2"])
def test_expression_bc_setting_derivative(expr, rng):
    """Test boundary conditions that use an expression."""
    grid = CartesianGrid([[0, 1], [0, 1]], 4)

    if expr == "1":

        def func(adjacent_value, dx, x, y, t):
            return 1

    elif expr == "x + y**2":

        def func(adjacent_value, dx, x, y, t):
            return x + y**2

    bc1 = grid.get_boundary_conditions({"derivative": expr})
    bc2 = grid.get_boundary_conditions({"derivative_expression": expr})
    bc3 = grid.get_boundary_conditions({"derivative_expression": func})
    bcs = [bc1, bc2, bc3]

    field = ScalarField.random_uniform(grid, rng=rng)
    f_ref = field.copy()
    f_ref.set_ghost_cells(bc1)

    for bc in bcs:
        f1 = field.copy()
        f1.set_ghost_cells(bc)
        np.testing.assert_almost_equal(f_ref._data_full, f1._data_full)

        f2 = field.copy()
        get_backend("numba").make_ghost_cell_setter(bc)(f2._data_full)
        np.testing.assert_almost_equal(f_ref._data_full, f2._data_full)


@pytest.mark.parametrize(("value_expr", "const_expr"), [("1", "1"), ("x", "y**2")])
def test_expression_bc_setting_mixed(value_expr, const_expr, rng):
    """Test boundary conditions that use an expression."""
    grid = CartesianGrid([[0, 1], [0, 1]], 4)

    if value_expr == "1":

        def value_func(adjacent_value, dx, x, y, t):
            return 1

    elif value_expr == "x":

        def value_func(adjacent_value, dx, x, y, t):
            return x

    if const_expr == "1":

        def const_func(adjacent_value, dx, x, y, t):
            return 1

    elif const_expr == "y**2":

        def const_func(adjacent_value, dx, x, y, t):
            return y**2

    bc1 = grid.get_boundary_conditions(
        {"type": "mixed", "value": value_expr, "const": const_expr}
    )
    bc2 = grid.get_boundary_conditions(
        {"type": "mixed_expr", "value": value_expr, "const": const_expr}
    )
    bc3 = grid.get_boundary_conditions(
        {"type": "mixed_expr", "value": value_func, "const": const_func}
    )
    bcs = [bc1, bc2, bc3]

    field = ScalarField.random_uniform(grid, rng=rng)
    f_ref = field.copy()
    f_ref.set_ghost_cells(bc1)

    for bc in bcs:
        f1 = field.copy()
        f1.set_ghost_cells(bc)
        np.testing.assert_almost_equal(f_ref._data_full, f1._data_full)

        f2 = field.copy()
        get_backend("numba").make_ghost_cell_setter(bc)(f2._data_full)
        np.testing.assert_almost_equal(f_ref._data_full, f2._data_full)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_operator(dim):
    """Test boundary conditions that use an expression in an operator."""
    grid = CartesianGrid([[0, 1]] * dim, 4)
    bc1 = grid.get_boundary_conditions({"value": 1})
    bc2 = grid.get_boundary_conditions({"virtual_point": "2 - value"})
    assert "field" in bc2.get_mathematical_representation("field")

    field = ScalarField(grid, 1)

    result = field.laplace(bc1)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc2)
    np.testing.assert_allclose(result.data, 0.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_value(dim):
    """Test boundary conditions that use an expression to calculate the value."""

    def unity(*args):
        return 1

    grid = CartesianGrid([[0, 1]] * dim, 4)
    bc1 = grid.get_boundary_conditions({"value": 1})
    bc2 = grid.get_boundary_conditions({"value_expression": "1"})
    bc3 = grid.get_boundary_conditions({"value_expression": unity})
    assert "field" in bc2.get_mathematical_representation("field")

    field = ScalarField(grid, 1)

    result = field.laplace(bc1)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc2)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc3)
    np.testing.assert_allclose(result.data, 0.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_derivative(dim):
    """Test boundary conditions that use an expression to calculate the derivative."""

    def zeros(*args):
        return 0

    grid = CartesianGrid([[0, 1]] * dim, 4)
    bc1 = grid.get_boundary_conditions({"derivative": 0})
    bc2 = grid.get_boundary_conditions({"derivative_expression": "0"})
    bc3 = grid.get_boundary_conditions({"derivative_expression": zeros})
    assert "field" in bc2.get_mathematical_representation("field")

    field = ScalarField(grid, 1)

    result = field.laplace(bc1)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc2)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc3)
    np.testing.assert_allclose(result.data, 0.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_mixed(dim):
    """Test boundary conditions that use an expression to calculate the derivative."""

    def zeros(*args):
        return 0

    grid = CartesianGrid([[0, 1]] * dim, 4)
    bc1 = grid.get_boundary_conditions({"mixed": 0})
    bc2 = grid.get_boundary_conditions({"mixed_expression": "0"})
    bc3 = grid.get_boundary_conditions({"mixed_expression": zeros})
    assert "field" in bc2.get_mathematical_representation("field")

    field = ScalarField(grid, 1)

    result = field.laplace(bc1)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc2)
    np.testing.assert_allclose(result.data, 0.0)
    result = field.laplace(bc3)
    np.testing.assert_allclose(result.data, 0.0)


def test_expression_invalid_args():
    """Test boundary conditions use an expression with invalid data."""
    grid = CartesianGrid([[0, 1]], 4)
    with pytest.raises(BCDataError):
        grid.get_boundary_conditions({"derivative_expression": "unknown(x)"})


def test_expression_bc_polar_grid():
    """Test whether expression BCs work on polar grids."""
    grid = PolarSymGrid(radius=1, shape=8)
    bc = {"r-": {"value": 1}, "r+": {"value_expression": "1"}}
    bcs = grid.get_boundary_conditions(bc)

    state = ScalarField.from_expression(grid, "0")
    bcs.set_ghost_cells(state._data_full)
    np.testing.assert_allclose(state.data, 0)
    assert state._data_full[0] == state._data_full[-1] == 2

    state._data_full[...] = 0
    bc_setter = get_backend("numba").make_ghost_cell_setter(bcs)
    bc_setter(state._data_full)
    np.testing.assert_allclose(state.data, 0)
    assert state._data_full[0] == state._data_full[-1] == 2


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("compiled", [True, False])
def test_expression_bc_specific_value(dim, compiled):
    """Test boundary conditions that use a value at a different position."""
    n = 2
    grid = CartesianGrid([[0, 1]] * dim, n)

    for i in range(-n - 1, n + 1):
        bc = {"type": "value_expression", "value": "value", "value_cell": i}

        bcs = {"x-": bc, "x+": "value"}
        if dim == 2:
            bcs["y"] = "value"
        bcs = grid.get_boundary_conditions(bcs)

        assert isinstance(bcs["left"], ExpressionValueBC)
        assert "field" in bcs["left"].get_mathematical_representation("field")
        assert "value_cell" in repr(bcs["left"])

        # set linearly increasing field
        field = ScalarField(grid, np.arange(n))
        field.data = field.data.T

        # determine function that sets the ghost cells
        if compiled:

            def set_bcs():
                get_backend("numba").make_ghost_cell_setter(bcs)(field._data_full)  # noqa: B023

        else:

            def set_bcs():
                field.set_ghost_cells(bcs)  # noqa: B023

        if i < -n or i > n - 1:
            # check ut-of-bounds errors
            with pytest.raises(IndexError):
                set_bcs()
        else:
            set_bcs()
            if dim == 1:
                np.testing.assert_allclose(field._data_full[0], field.data[i])
            else:
                np.testing.assert_allclose(field._data_full[0, 1:-1], field.data[i, :])


def test_expression_bc_user_func():
    """Test user functions in boundary expressions."""
    grid = UnitGrid([2])
    bc1 = grid.get_boundary_conditions({"virtual_point": "sin(value)"})
    bc2 = grid.get_boundary_conditions(
        {
            "type": "virtual_point",
            "value": "func(value)",
            "user_funcs": {"func": np.sin},
        }
    )
    for bc in [bc1, bc2]:
        field = ScalarField(grid, [1, 2])
        field.set_ghost_cells(bc)
        assert field._data_full[0] == pytest.approx(np.sin(1)), bc
        assert field._data_full[-1] == pytest.approx(np.sin(2)), bc


@pytest.mark.parametrize("dim", [1, 2])
def test_expression_bc_user_func_nojit(dim):
    """Test user functions in boundary expressions that cannot be compiled."""
    grid = UnitGrid([3] * dim)

    class C:
        def __call__(self, value):
            return value

    if dim == 1:

        def func(value, dx, x, t):
            return C()(value)

    elif dim == 2:

        def func(value, dx, x, y, t):
            return C()(value)

    bc = {"value_expression": func}

    # check setting boundary conditions using compiled setup
    bcs = grid.get_boundary_conditions(bc)
    field = ScalarField(grid, 1)
    get_backend("numba").make_ghost_cell_setter(bcs)(field._data_full)
    if dim == 1:
        np.testing.assert_allclose(field._data_full, 1)
    else:
        np.testing.assert_allclose(field._data_full[1:-1, :], 1)
        np.testing.assert_allclose(field._data_full[:, 1:-1], 1)

    # simulate a simple PDE
    field = ScalarField(grid, 1)
    eq = DiffusionPDE(bc=bc)
    res = eq.solve(field, 1, tracker=None)
    np.testing.assert_allclose(res.data, 1)


@pytest.mark.xfail
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_expression_bc_user_expr_nojit(dim):
    """Test user expressions in boundary expressions that cannot be compiled."""
    grid = UnitGrid([3] * dim)

    class C:
        factor = 2

        def __call__(self, value):
            return value**self.factor

    def func(value):
        return C()(value)

    bc = {
        "type": "value_expression",
        "value": "func(value)",
        "user_funcs": {"func": func},
    }

    # check setting boundary conditions using compiled setup
    bcs = grid.get_boundary_conditions(bc)
    field = ScalarField(grid, 1)
    get_backend("numpy").make_ghost_cell_setter(bcs)(field._data_full)
    if dim == 1:
        np.testing.assert_allclose(field._data_full, 1)
    elif dim == 2:
        np.testing.assert_allclose(field._data_full[1:-1, :], 1)
        np.testing.assert_allclose(field._data_full[:, 1:-1], 1)
    else:
        np.testing.assert_allclose(field._data_full[1:-1, 1:-1, :], 1)
        np.testing.assert_allclose(field._data_full[1:-1, :, 1:-1], 1)
        np.testing.assert_allclose(field._data_full[:, 1:-1, 1:-1], 1)

    # simulate a simple PDE
    field = ScalarField(grid, 1)
    eq = DiffusionPDE(bc=bc)
    res = eq.solve(field, 1, tracker=None)
    np.testing.assert_allclose(res.data, 1)


def test_getting_registered_bcs():
    """Test the functions that return the registered BCs."""
    assert isinstance(registered_boundary_condition_classes(), dict)
    assert isinstance(registered_boundary_condition_names(), dict)


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("target", ["value", "derivative"])
def test_user_bcs_numpy(dim, target):
    """Test setting user BCs."""
    value = np.arange(3) if dim == 2 else 1
    grid = UnitGrid([3] * dim)
    bcs = grid.get_boundary_conditions({"type": "user"})

    # use normal method to set BCs
    f1 = ScalarField(grid)
    f1.set_ghost_cells(bc={target: value})

    # use user method to set BCs
    f2 = ScalarField(grid)

    # test whether normal call is a no-op
    f2._data_full = 3
    f2.set_ghost_cells(bc=bcs)
    np.testing.assert_allclose(f2._data_full, 3)
    f2.set_ghost_cells(bc=bcs, args={"t": 1})
    np.testing.assert_allclose(f2._data_full, 3)
    f2._data_full = 0

    # test whether calling setter with user data works properly
    bcs.set_ghost_cells(f2._data_full, args={target: value})

    np.testing.assert_allclose(f1._data_full, f2._data_full)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("target", ["value", "derivative"])
def test_user_bcs_numba(dim, target):
    """Test setting user BCs."""
    if dim == 1:
        value = 1
    elif dim == 2:
        value = np.arange(3)
    elif dim == 3:
        value = np.arange(9).reshape(3, 3)
    grid = UnitGrid([3] * dim)
    bcs = grid.get_boundary_conditions({"type": "user"})

    # use normal method to set BCs
    f1 = ScalarField(grid)
    f1.set_ghost_cells(bc={target: value})

    # use user method to set BCs
    f2 = ScalarField(grid)
    setter = get_backend("numba").make_ghost_cell_setter(bcs)

    # test whether normal call is a no-op
    f2._data_full = 3
    setter(f2._data_full)
    np.testing.assert_allclose(f2._data_full, 3)
    setter(f2._data_full, args={"t": 1})
    np.testing.assert_allclose(f2._data_full, 3)
    f2._data_full = 0

    # test whether calling setter with user data works properly
    setter(f2._data_full, args={target: value})
    np.testing.assert_allclose(f1._data_full, f2._data_full)


def test_mpi_bc():
    """Test some basic methods of _MPIBC."""
    grid = UnitGrid([4], periodic=True)
    mesh = GridMesh.from_grid(grid, decomposition=[2])
    assert len(mesh) == 2

    bc = _MPIBC(mesh, axis=0, upper=True)
    assert isinstance(bc.get_mathematical_representation(), str)
    assert bc == _MPIBC(mesh, axis=0, upper=True, node_id=0)
    assert bc != _MPIBC(mesh, axis=0, upper=True, node_id=1)


def test_normal_bcs_corner_ghost_cells():
    """Test that corner ghost cells are properly set for normal boundary conditions."""
    from pde import VectorField, Tensor2Field

    grid = UnitGrid([4, 4], periodic=False)

    # Test VectorField normal_value BC with varying data to check signs
    data = np.zeros((2,) + grid.shape)
    data[0] = np.arange(4 * 4).reshape(4, 4) + 1
    data[1] = np.arange(4 * 4).reshape(4, 4) + 10
    vector = VectorField(grid, data=data)
    bcs = grid.get_boundary_conditions({"normal_value": 5}, rank=1)
    vector.set_ghost_cells(bcs)

    # Check x-axis boundaries (normal component = 0)
    # Lower x: ghost = 2*5 - adjacent = 10 - [1,2,3,4] = [9,8,7,6]
    np.testing.assert_allclose(vector._data_full[0, 0, 1:-1], [9, 8, 7, 6])
    # Upper x: ghost = 2*5 - adjacent = 10 - [13,14,15,16] = [-3,-4,-5,-6]
    np.testing.assert_allclose(vector._data_full[0, -1, 1:-1], [-3, -4, -5, -6])
    # Non-normal components should remain unchanged at boundaries
    np.testing.assert_allclose(vector._data_full[1, 0, 1:-1], 0)

    # Check y-axis boundaries (normal component = 1)
    # Lower y: ghost = 2*5 - adjacent = 10 - [10,14,18,22] = [0,-4,-8,-12]
    np.testing.assert_allclose(vector._data_full[1, 1:-1, 0], [0, -4, -8, -12])
    # Upper y: ghost = 2*5 - adjacent = 10 - [13,17,21,25] = [-3,-7,-11,-15]
    np.testing.assert_allclose(vector._data_full[1, 1:-1, -1], [-3, -7, -11, -15])
    # Non-normal components should remain unchanged at boundaries
    np.testing.assert_allclose(vector._data_full[0, 1:-1, 0], 0)

    # Verify corners are also set (finite values)
    assert np.isfinite(vector._data_full[0, 0, 0])
    assert np.isfinite(vector._data_full[0, 0, -1])
    assert np.isfinite(vector._data_full[1, 0, 0])
    assert np.isfinite(vector._data_full[1, 0, -1])

    # Test VectorField normal_derivative BC with varying data
    vector2 = VectorField(grid, data=data.copy())
    bcs2 = grid.get_boundary_conditions({"normal_derivative": 2}, rank=1)
    vector2.set_ghost_cells(bcs2)

    # Check x-axis boundaries
    # Lower x: ghost = adjacent + derivative*dx = [1,2,3,4] + 2 = [3,4,5,6]
    np.testing.assert_allclose(vector2._data_full[0, 0, 1:-1], [3, 4, 5, 6])
    # Upper x: ghost = adjacent + derivative*dx = [13,14,15,16] + 2 = [15,16,17,18]
    np.testing.assert_allclose(vector2._data_full[0, -1, 1:-1], [15, 16, 17, 18])

    # Check y-axis boundaries
    # Lower y: ghost = adjacent + derivative*dx = [10,14,18,22] + 2 = [12,16,20,24]
    np.testing.assert_allclose(vector2._data_full[1, 1:-1, 0], [12, 16, 20, 24])
    # Upper y: ghost = adjacent + derivative*dx = [13,17,21,25] + 2 = [15,19,23,27]
    np.testing.assert_allclose(vector2._data_full[1, 1:-1, -1], [15, 19, 23, 27])


def test_normal_mixed_bc_parsing():
    """Test that normal_mixed BC with const parameter is parsed correctly."""
    from pde import VectorField

    grid = UnitGrid([4, 4], periodic=False)

    # This format used to fail before the fix
    vector = VectorField(grid, data=np.ones((2,) + grid.shape))
    bcs = grid.get_boundary_conditions({"normal_mixed": 1, "const": 3}, rank=1)
    vector.set_ghost_cells(bcs)

    # Check that the BC was applied
    assert vector._data_full[0, 0, 1] > 0  # ghost cell was set


def test_tensor2field_normal_bcs():
    """Test normal boundary conditions on Tensor2Field."""
    from pde import Tensor2Field

    grid = UnitGrid([4, 4], periodic=False)

    # Test normal_value BC on Tensor2Field
    tensor = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
    bcs = grid.get_boundary_conditions({"normal_value": 5}, rank=2)
    tensor.set_ghost_cells(bcs)

    # Check that components with last index = normal axis are set
    expected = 2 * 5 - 1
    # x-axis boundaries (axis=0): last index=0 should be set (interior points)
    np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1], expected)
    np.testing.assert_allclose(tensor._data_full[:, 0, -1, 1:-1], expected)
    # y-axis boundaries (axis=1): last index=1 should be set (interior points)
    np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0], expected)
    np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, -1], expected)
    # Verify corners are also set (finite values)
    assert np.all(np.isfinite(tensor._data_full[:, 0, 0, [0, -1]]))
    assert np.all(np.isfinite(tensor._data_full[:, 1, [0, -1], 0]))


def test_normal_curvature_bc():
    """Test normal_curvature boundary condition on vector fields."""
    from pde import VectorField

    grid = UnitGrid([4, 4], periodic=False)

    # Test normal_curvature BC (extrapolation)
    vector = VectorField(grid, data=np.ones((2,) + grid.shape))
    bcs = grid.get_boundary_conditions({"normal_curvature": 0}, rank=1)
    vector.set_ghost_cells(bcs)

    # With curvature=0 (extrapolation), ghost cells should equal adjacent cells
    np.testing.assert_allclose(vector._data_full[0, 0, 1:-1], 1.0)
    np.testing.assert_allclose(vector._data_full[0, -1, 1:-1], 1.0)


def test_all_bc_types_consistent():
    """Test that all BC types work consistently across scalar, vector, and tensor fields."""
    from pde import ScalarField, VectorField, Tensor2Field

    grid = UnitGrid([3, 3], periodic=False)

    bc_types = [
        ("value", 2, 2 * 2 - 1),  # Dirichlet
        ("derivative", 1, 1 + 1 * 1),  # Neumann
        ("curvature", 0, 1.0),  # Curvature (extrapolation)
    ]

    for bc_name, bc_value, expected in bc_types:
        # Scalar field
        scalar = ScalarField(grid, data=np.ones(grid.shape))
        bcs_scalar = grid.get_boundary_conditions({bc_name: bc_value})
        scalar.set_ghost_cells(bcs_scalar)
        np.testing.assert_allclose(scalar._data_full[0, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[-1, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, 0], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, -1], expected)

        # Vector field with normal BC
        vector = VectorField(grid, data=np.ones((2,) + grid.shape))
        bcs_vector = grid.get_boundary_conditions({f"normal_{bc_name}": bc_value}, rank=1)
        vector.set_ghost_cells(bcs_vector)
        np.testing.assert_allclose(vector._data_full[0, 0, 1:-1], expected)
        np.testing.assert_allclose(vector._data_full[0, -1, 1:-1], expected)
        np.testing.assert_allclose(vector._data_full[1, 1:-1, 0], expected)
        np.testing.assert_allclose(vector._data_full[1, 1:-1, -1], expected)

        # Tensor field with normal BC
        tensor = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
        bcs_tensor = grid.get_boundary_conditions({f"normal_{bc_name}": bc_value}, rank=2)
        tensor.set_ghost_cells(bcs_tensor)
        np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1], expected)
        np.testing.assert_allclose(tensor._data_full[:, 0, -1, 1:-1], expected)
        np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0], expected)
        np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, -1], expected)


def test_normal_mixed_bc_multi_component():
    """Test normal_mixed boundary condition with multi-component data."""
    from pde import VectorField, Tensor2Field

    grid = UnitGrid([4, 4], periodic=False)

    # Test VectorField normal_mixed BC
    vector = VectorField(grid, data=np.ones((2,) + grid.shape))
    bcs = grid.get_boundary_conditions({"normal_mixed": 1, "const": 3}, rank=1)
    vector.set_ghost_cells(bcs)

    # Check ghost cells are set (interior points of boundary)
    # Mixed BC formula: ghost = (2*dx*const + (2 - value*dx)*adjacent) / (value*dx + 2)
    # For dx=1, value=1, const=3, adjacent=1: (2*3 + (2-1)*1) / (1+2) = 7/3 ≈ 2.333
    expected = (2 * 1 * 3 + (2 - 1 * 1) * 1) / (1 * 1 + 2)
    np.testing.assert_allclose(vector._data_full[0, 0, 1:-1], expected)
    np.testing.assert_allclose(vector._data_full[0, -1, 1:-1], expected)
    np.testing.assert_allclose(vector._data_full[1, 1:-1, 0], expected)
    np.testing.assert_allclose(vector._data_full[1, 1:-1, -1], expected)
    # Verify corners are also set (finite values)
    assert np.isfinite(vector._data_full[0, 0, 0])
    assert np.isfinite(vector._data_full[0, 0, -1])

    # Test Tensor2Field normal_mixed BC
    tensor = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
    bcs_tensor = grid.get_boundary_conditions(
        {"normal_mixed": [1, 2], "const": [3, 4]}, rank=2
    )
    tensor.set_ghost_cells(bcs_tensor)

    # Check x-axis boundaries: last index=0 should be set
    # For component i=0: value=1, const=3 -> (2*3 + (2-1)*1) / (1+2) = 7/3
    # For component i=1: value=2, const=4 -> (2*4 + (2-2)*1) / (2+2) = 8/4 = 2
    expected_x = np.array([7 / 3, 2.0])
    np.testing.assert_allclose(
        tensor._data_full[0, 0, 0, 1:-1], expected_x[0]
    )
    np.testing.assert_allclose(
        tensor._data_full[1, 0, 0, 1:-1], expected_x[1]
    )
    # Check y-axis boundaries: last index=1 should be set
    np.testing.assert_allclose(
        tensor._data_full[0, 1, 1:-1, 0], expected_x[0]
    )
    np.testing.assert_allclose(
        tensor._data_full[1, 1, 1:-1, 0], expected_x[1]
    )


def test_tensor2field_normal_bc_vector_values():
    """Test Tensor2Field normal BC with vector values for proper broadcasting."""
    from pde import Tensor2Field

    grid = UnitGrid([4, 4], periodic=False)

    # Test normal_value with vector values
    tensor = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
    bcs = grid.get_boundary_conditions({"normal_value": [1, 2]}, rank=2)
    tensor.set_ghost_cells(bcs)

    # x-axis boundaries: last index=0, values [1, 2] broadcast to first index
    expected_x = 2 * np.array([1, 2]) - 1  # [1, 3]
    for i in range(2):
        np.testing.assert_allclose(tensor._data_full[i, 0, 0, 1:-1], expected_x[i])
        np.testing.assert_allclose(tensor._data_full[i, 0, -1, 1:-1], expected_x[i])

    # y-axis boundaries: last index=1, values [1, 2] broadcast to first index
    expected_y = 2 * np.array([1, 2]) - 1  # [1, 3]
    for i in range(2):
        np.testing.assert_allclose(tensor._data_full[i, 1, 1:-1, 0], expected_y[i])
        np.testing.assert_allclose(tensor._data_full[i, 1, 1:-1, -1], expected_y[i])

    # Test normal_derivative with vector values
    tensor2 = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
    bcs2 = grid.get_boundary_conditions({"normal_derivative": [1, 2]}, rank=2)
    tensor2.set_ghost_cells(bcs2)

    expected_deriv = 1 + np.array([1, 2]) * 1  # [2, 3]
    for i in range(2):
        np.testing.assert_allclose(tensor2._data_full[i, 0, 0, 1:-1], expected_deriv[i])
        np.testing.assert_allclose(tensor2._data_full[i, 1, 1:-1, 0], expected_deriv[i])


def test_all_normal_bc_types_corners():
    """Test that all normal BC types properly set corner ghost cells with correct values."""
    from pde import ScalarField, VectorField, Tensor2Field

    grid = UnitGrid([4, 4], periodic=False)

    # Test all normal BC types on VectorField with varying data
    data = np.zeros((2,) + grid.shape)
    data[0] = np.arange(4 * 4).reshape(4, 4) + 1
    data[1] = np.arange(4 * 4).reshape(4, 4) + 10

    bc_configs = [
        ("normal_value", 5, 2 * 5),  # ghost = 10 - adjacent
        ("normal_derivative", 2, 2),  # ghost = adjacent + 2
        ("normal_curvature", 0, "extrapolate"),  # ghost = 2*adj1 - adj2
    ]

    for bc_name, bc_value, _ in bc_configs:
        vector = VectorField(grid, data=data.copy())
        bcs = grid.get_boundary_conditions({bc_name: bc_value}, rank=1)
        vector.set_ghost_cells(bcs)

        # All ghost cells should be finite (including corners)
        assert np.all(np.isfinite(vector._data_full)), f"Failed for {bc_name}"

        # Check specific corners have valid values
        for comp in range(2):
            assert np.isfinite(vector._data_full[comp, 0, 0])
            assert np.isfinite(vector._data_full[comp, 0, -1])
            assert np.isfinite(vector._data_full[comp, -1, 0])
            assert np.isfinite(vector._data_full[comp, -1, -1])

        # Check boundary values for x-axis (normal component = 0)
        if bc_name == "normal_value":
            np.testing.assert_allclose(vector._data_full[0, 0, 1:-1], [9, 8, 7, 6])
            np.testing.assert_allclose(vector._data_full[0, -1, 1:-1], [-3, -4, -5, -6])
        elif bc_name == "normal_derivative":
            np.testing.assert_allclose(vector._data_full[0, 0, 1:-1], [3, 4, 5, 6])
            np.testing.assert_allclose(vector._data_full[0, -1, 1:-1], [15, 16, 17, 18])
        elif bc_name == "normal_curvature":
            np.testing.assert_allclose(vector._data_full[0, 0, 1:-1], [-3, -2, -1, 0])

    # Test all normal BC types on Tensor2Field
    for bc_name, bc_value, _ in bc_configs:
        tensor = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
        bcs = grid.get_boundary_conditions({bc_name: bc_value}, rank=2)
        tensor.set_ghost_cells(bcs)

        # All ghost cells should be finite (including corners)
        assert np.all(np.isfinite(tensor._data_full)), f"Failed for {bc_name}"

        # Check boundary values
        if bc_name == "normal_value":
            expected = 2 * 5 - 1
            np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1], expected)
            np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0], expected)
        elif bc_name == "normal_derivative":
            expected = 1 + 2 * 1
            np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1], expected)
            np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0], expected)
        elif bc_name == "normal_curvature":
            np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1], 1.0)
            np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0], 1.0)


def test_mixed_bc_corner_ghost_cells():
    """Test that mixed BC properly sets corner ghost cells."""
    from pde import ScalarField, VectorField

    grid = UnitGrid([4, 4], periodic=False)

    # Scalar field mixed BC
    scalar = ScalarField(grid, data=np.ones(grid.shape))
    bcs_scalar = grid.get_boundary_conditions({"mixed": 1, "const": 3})
    scalar.set_ghost_cells(bcs_scalar)

    # Check interior boundary points
    expected = (2 * 1 * 3 + (2 - 1 * 1) * 1) / (1 * 1 + 2)  # 7/3
    np.testing.assert_allclose(scalar._data_full[0, 1:-1], expected)
    np.testing.assert_allclose(scalar._data_full[-1, 1:-1], expected)
    np.testing.assert_allclose(scalar._data_full[1:-1, 0], expected)
    np.testing.assert_allclose(scalar._data_full[1:-1, -1], expected)
    # Check corners are finite
    assert np.isfinite(scalar._data_full[0, 0])
    assert np.isfinite(scalar._data_full[0, -1])
    assert np.isfinite(scalar._data_full[-1, 0])
    assert np.isfinite(scalar._data_full[-1, -1])

    # Vector field normal_mixed BC
    vector = VectorField(grid, data=np.ones((2,) + grid.shape))
    bcs_vector = grid.get_boundary_conditions({"normal_mixed": 1, "const": 3}, rank=1)
    vector.set_ghost_cells(bcs_vector)

    # Check corners are finite for all components
    for comp in range(2):
        assert np.isfinite(vector._data_full[comp, 0, 0])
        assert np.isfinite(vector._data_full[comp, 0, -1])
        assert np.isfinite(vector._data_full[comp, -1, 0])
        assert np.isfinite(vector._data_full[comp, -1, -1])


def test_bc_consistency_3d():
    """Test BC consistency on 3D grids across field types with explicit value checks."""
    from pde import ScalarField, VectorField, Tensor2Field

    grid = UnitGrid([3, 3, 3], periodic=False)

    # Test ScalarField
    scalar = ScalarField(grid, data=np.ones(grid.shape))
    bcs_scalar = grid.get_boundary_conditions({"value": 2})
    scalar.set_ghost_cells(bcs_scalar)
    expected_scalar = 2 * 2 - 1
    np.testing.assert_allclose(scalar._data_full[0, 1:-1, 1:-1], expected_scalar)
    np.testing.assert_allclose(scalar._data_full[-1, 1:-1, 1:-1], expected_scalar)
    np.testing.assert_allclose(scalar._data_full[1:-1, 0, 1:-1], expected_scalar)
    np.testing.assert_allclose(scalar._data_full[1:-1, -1, 1:-1], expected_scalar)
    np.testing.assert_allclose(scalar._data_full[1:-1, 1:-1, 0], expected_scalar)
    np.testing.assert_allclose(scalar._data_full[1:-1, 1:-1, -1], expected_scalar)
    assert np.isfinite(scalar._data_full[0, 0, 0])

    # Test VectorField with normal BC
    vector = VectorField(grid, data=np.ones((3,) + grid.shape))
    bcs_vector = grid.get_boundary_conditions({"normal_value": 5}, rank=1)
    vector.set_ghost_cells(bcs_vector)
    expected_vector = 2 * 5 - 1
    # Check x-axis boundaries set component 0
    np.testing.assert_allclose(vector._data_full[0, 0, 1:-1, 1:-1], expected_vector)
    # Check y-axis boundaries set component 1
    np.testing.assert_allclose(vector._data_full[1, 1:-1, 0, 1:-1], expected_vector)
    # Check z-axis boundaries set component 2
    np.testing.assert_allclose(vector._data_full[2, 1:-1, 1:-1, 0], expected_vector)
    assert np.isfinite(vector._data_full[0, 0, 0, 0])
    assert np.isfinite(vector._data_full[1, 0, 0, 0])
    assert np.isfinite(vector._data_full[2, 0, 0, 0])

    # Test Tensor2Field with normal BC
    tensor = Tensor2Field(grid, data=np.ones((3, 3) + grid.shape))
    bcs_tensor = grid.get_boundary_conditions({"normal_value": 5}, rank=2)
    tensor.set_ghost_cells(bcs_tensor)
    # Check x-axis boundaries: last index=0
    np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1, 1:-1], expected_vector)
    # Check y-axis boundaries: last index=1
    np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0, 1:-1], expected_vector)
    # Check z-axis boundaries: last index=2
    np.testing.assert_allclose(tensor._data_full[:, 2, 1:-1, 1:-1, 0], expected_vector)
    assert np.isfinite(tensor._data_full[0, 0, 0, 0, 0])
    assert np.isfinite(tensor._data_full[1, 1, 0, 0, 0])
    assert np.isfinite(tensor._data_full[2, 2, 0, 0, 0])


def test_scalar_field_all_bc_types_corners():
    """Test that all BC types properly set corner ghost cells for ScalarField."""
    from pde import ScalarField

    grid = UnitGrid([4, 4], periodic=False)

    bc_configs = [
        ("value", 2, 2 * 2 - 1),  # Dirichlet
        ("derivative", 1, 1 + 1 * 1),  # Neumann
        ("curvature", 0, 1.0),  # Curvature (extrapolation)
    ]

    for bc_name, bc_value, expected in bc_configs:
        scalar = ScalarField(grid, data=np.ones(grid.shape))
        bcs = grid.get_boundary_conditions({bc_name: bc_value})
        scalar.set_ghost_cells(bcs)

        # Check interior boundary points
        np.testing.assert_allclose(scalar._data_full[0, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[-1, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, 0], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, -1], expected)

        # Check corners are finite
        assert np.isfinite(scalar._data_full[0, 0])
        assert np.isfinite(scalar._data_full[0, -1])
        assert np.isfinite(scalar._data_full[-1, 0])
        assert np.isfinite(scalar._data_full[-1, -1])


def test_tensor2field_all_normal_bc_types():
    """Test all normal BC types on Tensor2Field with proper value checking."""
    from pde import Tensor2Field

    grid = UnitGrid([4, 4], periodic=False)

    # Test normal_value
    tensor = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
    bcs = grid.get_boundary_conditions({"normal_value": 5}, rank=2)
    tensor.set_ghost_cells(bcs)
    expected = 2 * 5 - 1
    np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1], expected)
    np.testing.assert_allclose(tensor._data_full[:, 0, -1, 1:-1], expected)
    np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0], expected)
    np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, -1], expected)
    # Check corners are finite
    assert np.isfinite(tensor._data_full[0, 0, 0, 0])
    assert np.isfinite(tensor._data_full[1, 0, 0, 0])

    # Test normal_derivative
    tensor2 = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
    bcs2 = grid.get_boundary_conditions({"normal_derivative": 2}, rank=2)
    tensor2.set_ghost_cells(bcs2)
    expected2 = 1 + 2 * 1
    np.testing.assert_allclose(tensor2._data_full[:, 0, 0, 1:-1], expected2)
    np.testing.assert_allclose(tensor2._data_full[:, 0, -1, 1:-1], expected2)
    np.testing.assert_allclose(tensor2._data_full[:, 1, 1:-1, 0], expected2)
    np.testing.assert_allclose(tensor2._data_full[:, 1, 1:-1, -1], expected2)

    # Test normal_curvature
    tensor3 = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
    bcs3 = grid.get_boundary_conditions({"normal_curvature": 0}, rank=2)
    tensor3.set_ghost_cells(bcs3)
    np.testing.assert_allclose(tensor3._data_full[:, 0, 0, 1:-1], 1.0)
    np.testing.assert_allclose(tensor3._data_full[:, 0, -1, 1:-1], 1.0)
    np.testing.assert_allclose(tensor3._data_full[:, 1, 1:-1, 0], 1.0)
    np.testing.assert_allclose(tensor3._data_full[:, 1, 1:-1, -1], 1.0)

    # Test normal_mixed
    tensor4 = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
    bcs4 = grid.get_boundary_conditions({"normal_mixed": 1, "const": 3}, rank=2)
    tensor4.set_ghost_cells(bcs4)
    expected4 = (2 * 1 * 3 + (2 - 1 * 1) * 1) / (1 * 1 + 2)  # 7/3
    np.testing.assert_allclose(tensor4._data_full[:, 0, 0, 1:-1], expected4)
    np.testing.assert_allclose(tensor4._data_full[:, 0, -1, 1:-1], expected4)
    np.testing.assert_allclose(tensor4._data_full[:, 1, 1:-1, 0], expected4)
    np.testing.assert_allclose(tensor4._data_full[:, 1, 1:-1, -1], expected4)


def test_bc_consistency_3d_all_types():
    """Test all BC types on 3D grids with detailed value checking."""
    from pde import ScalarField, VectorField, Tensor2Field

    grid = UnitGrid([3, 3, 3], periodic=False)

    # Test ScalarField with all BC types
    bc_configs = [
        ("value", 2, 2 * 2 - 1),
        ("derivative", 1, 1 + 1 * 1),
        ("curvature", 0, 1.0),
    ]

    for bc_name, bc_value, expected in bc_configs:
        scalar = ScalarField(grid, data=np.ones(grid.shape))
        bcs = grid.get_boundary_conditions({bc_name: bc_value})
        scalar.set_ghost_cells(bcs)
        np.testing.assert_allclose(scalar._data_full[0, 1:-1, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[-1, 1:-1, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, 0, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, -1, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, 1:-1, 0], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, 1:-1, -1], expected)
        # Check corners/edges have valid values
        assert np.isfinite(scalar._data_full[0, 0, 0])
        assert np.isfinite(scalar._data_full[0, 0, -1])
        assert np.isfinite(scalar._data_full[-1, -1, -1])

    # Test VectorField with all normal BC types
    for bc_name, bc_value, expected in bc_configs:
        vector = VectorField(grid, data=np.ones((3,) + grid.shape))
        bcs = grid.get_boundary_conditions({f"normal_{bc_name}": bc_value}, rank=1)
        vector.set_ghost_cells(bcs)
        # Check x-axis boundaries set component 0
        np.testing.assert_allclose(vector._data_full[0, 0, 1:-1, 1:-1], expected)
        # Check y-axis boundaries set component 1
        np.testing.assert_allclose(vector._data_full[1, 1:-1, 0, 1:-1], expected)
        # Check z-axis boundaries set component 2
        np.testing.assert_allclose(vector._data_full[2, 1:-1, 1:-1, 0], expected)
        # Check corners have valid values
        assert np.isfinite(vector._data_full[0, 0, 0, 0])
        assert np.isfinite(vector._data_full[1, 0, 0, 0])
        assert np.isfinite(vector._data_full[2, 0, 0, 0])

    # Test Tensor2Field with all normal BC types
    for bc_name, bc_value, expected in bc_configs:
        tensor = Tensor2Field(grid, data=np.ones((3, 3) + grid.shape))
        bcs = grid.get_boundary_conditions({f"normal_{bc_name}": bc_value}, rank=2)
        tensor.set_ghost_cells(bcs)
        # Check x-axis boundaries: last index=0
        np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1, 1:-1], expected)
        # Check y-axis boundaries: last index=1
        np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0, 1:-1], expected)
        # Check z-axis boundaries: last index=2
        np.testing.assert_allclose(tensor._data_full[:, 2, 1:-1, 1:-1, 0], expected)
        # Check corners have valid values
        assert np.isfinite(tensor._data_full[0, 0, 0, 0, 0])
        assert np.isfinite(tensor._data_full[1, 1, 0, 0, 0])
        assert np.isfinite(tensor._data_full[2, 2, 0, 0, 0])


def test_3d_normal_mixed_bc():
    """Test normal_mixed BC on 3D grid with VectorField and Tensor2Field with explicit values."""
    from pde import VectorField, Tensor2Field

    grid = UnitGrid([3, 3, 3], periodic=False)

    # Test VectorField normal_mixed
    vector = VectorField(grid, data=np.ones((3,) + grid.shape))
    bcs = grid.get_boundary_conditions({"normal_mixed": 1, "const": 3}, rank=1)
    vector.set_ghost_cells(bcs)
    expected = (2 * 1 * 3 + (2 - 1 * 1) * 1) / (1 * 1 + 2)  # 7/3
    np.testing.assert_allclose(vector._data_full[0, 0, 1:-1, 1:-1], expected)
    np.testing.assert_allclose(vector._data_full[0, -1, 1:-1, 1:-1], expected)
    np.testing.assert_allclose(vector._data_full[1, 1:-1, 0, 1:-1], expected)
    np.testing.assert_allclose(vector._data_full[1, 1:-1, -1, 1:-1], expected)
    np.testing.assert_allclose(vector._data_full[2, 1:-1, 1:-1, 0], expected)
    np.testing.assert_allclose(vector._data_full[2, 1:-1, 1:-1, -1], expected)
    # Check corners have valid values
    assert np.isfinite(vector._data_full[0, 0, 0, 0])
    assert np.isfinite(vector._data_full[1, 0, 0, 0])
    assert np.isfinite(vector._data_full[2, 0, 0, 0])

    # Test Tensor2Field normal_mixed
    tensor = Tensor2Field(grid, data=np.ones((3, 3) + grid.shape))
    bcs2 = grid.get_boundary_conditions({"normal_mixed": 1, "const": 3}, rank=2)
    tensor.set_ghost_cells(bcs2)
    np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1, 1:-1], expected)
    np.testing.assert_allclose(tensor._data_full[:, 0, -1, 1:-1, 1:-1], expected)
    np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0, 1:-1], expected)
    np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, -1, 1:-1], expected)
    np.testing.assert_allclose(tensor._data_full[:, 2, 1:-1, 1:-1, 0], expected)
    np.testing.assert_allclose(tensor._data_full[:, 2, 1:-1, 1:-1, -1], expected)
    # Check corners have valid values
    assert np.isfinite(tensor._data_full[0, 0, 0, 0, 0])
    assert np.isfinite(tensor._data_full[1, 1, 0, 0, 0])
    assert np.isfinite(tensor._data_full[2, 2, 0, 0, 0])


def test_vectorfield_normal_mixed_vector_values():
    """Test VectorField normal_mixed BC with proper values."""
    from pde import VectorField

    grid = UnitGrid([4, 4], periodic=False)

    vector = VectorField(grid, data=np.ones((2,) + grid.shape))
    bcs = grid.get_boundary_conditions(
        {"normal_mixed": 1, "const": 3}, rank=1
    )
    vector.set_ghost_cells(bcs)

    expected = (2 * 1 * 3 + (2 - 1 * 1) * 1) / (1 * 1 + 2)  # 7/3
    np.testing.assert_allclose(vector._data_full[0, 0, 1:-1], expected)
    np.testing.assert_allclose(vector._data_full[0, -1, 1:-1], expected)
    np.testing.assert_allclose(vector._data_full[1, 1:-1, 0], expected)
    np.testing.assert_allclose(vector._data_full[1, 1:-1, -1], expected)

    assert np.isfinite(vector._data_full[0, 0, 0])
    assert np.isfinite(vector._data_full[0, 0, -1])
    assert np.isfinite(vector._data_full[1, 0, 0])
    assert np.isfinite(vector._data_full[1, 0, -1])


def test_tensor2field_normal_mixed_vector_values():
    """Test Tensor2Field normal_mixed BC with vector values for broadcasting."""
    from pde import Tensor2Field

    grid = UnitGrid([4, 4], periodic=False)

    tensor = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
    bcs = grid.get_boundary_conditions(
        {"normal_mixed": [1, 2], "const": [3, 4]}, rank=2
    )
    tensor.set_ghost_cells(bcs)

    # Check x-axis boundaries (last index=0):
    # For first tensor index 0: value=1, const=3 -> 7/3
    # For first tensor index 1: value=2, const=4 -> 2
    expected_x0 = (2 * 1 * 3 + (2 - 1 * 1) * 1) / (1 * 1 + 2)
    expected_x1 = (2 * 1 * 4 + (2 - 2 * 1) * 1) / (2 * 1 + 2)
    np.testing.assert_allclose(tensor._data_full[0, 0, 0, 1:-1], expected_x0)
    np.testing.assert_allclose(tensor._data_full[1, 0, 0, 1:-1], expected_x1)
    np.testing.assert_allclose(tensor._data_full[0, 0, -1, 1:-1], expected_x0)
    np.testing.assert_allclose(tensor._data_full[1, 0, -1, 1:-1], expected_x1)

    # Check y-axis boundaries (last index=1):
    np.testing.assert_allclose(tensor._data_full[0, 1, 1:-1, 0], expected_x0)
    np.testing.assert_allclose(tensor._data_full[1, 1, 1:-1, 0], expected_x1)
    np.testing.assert_allclose(tensor._data_full[0, 1, 1:-1, -1], expected_x0)
    np.testing.assert_allclose(tensor._data_full[1, 1, 1:-1, -1], expected_x1)

    # Check corners are finite
    assert np.isfinite(tensor._data_full[0, 0, 0, 0])
    assert np.isfinite(tensor._data_full[1, 0, 0, 0])
    assert np.isfinite(tensor._data_full[0, 1, 0, 0])
    assert np.isfinite(tensor._data_full[1, 1, 0, 0])


def test_no_garbage_data_in_ghost_cells():
    """Test that no garbage data (uninitialized values) exists in ghost cells with explicit value checks."""
    from pde import ScalarField, VectorField, Tensor2Field

    grid = UnitGrid([4, 4], periodic=False)

    bc_configs = [
        ("value", 2, None, 2 * 2 - 1),
        ("derivative", 1, None, 1 + 1 * 1),
        ("mixed", 1, 3, (2 * 1 * 3 + (2 - 1 * 1) * 1) / (1 * 1 + 2)),
        ("curvature", 0, None, 1.0),
    ]

    for bc_name, bc_value, bc_const, expected in bc_configs:
        # ScalarField
        if bc_name == "mixed":
            bcs_scalar = grid.get_boundary_conditions(
                {bc_name: bc_value, "const": bc_const}
            )
        else:
            bcs_scalar = grid.get_boundary_conditions({bc_name: bc_value})
        scalar = ScalarField(grid, data=np.ones(grid.shape))
        scalar.set_ghost_cells(bcs_scalar)
        np.testing.assert_allclose(scalar._data_full[0, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[-1, 1:-1], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, 0], expected)
        np.testing.assert_allclose(scalar._data_full[1:-1, -1], expected)
        # Check corners
        assert np.isfinite(scalar._data_full[0, 0])
        assert np.isfinite(scalar._data_full[0, -1])
        assert np.isfinite(scalar._data_full[-1, 0])
        assert np.isfinite(scalar._data_full[-1, -1])

        # VectorField with normal BC
        if bc_name == "mixed":
            bcs_vector = grid.get_boundary_conditions(
                {f"normal_{bc_name}": bc_value, "const": bc_const}, rank=1
            )
        else:
            bcs_vector = grid.get_boundary_conditions(
                {f"normal_{bc_name}": bc_value}, rank=1
            )
        vector = VectorField(grid, data=np.ones((2,) + grid.shape))
        vector.set_ghost_cells(bcs_vector)
        # Check x-axis boundaries set component 0
        np.testing.assert_allclose(vector._data_full[0, 0, 1:-1], expected)
        np.testing.assert_allclose(vector._data_full[0, -1, 1:-1], expected)
        # Check y-axis boundaries set component 1
        np.testing.assert_allclose(vector._data_full[1, 1:-1, 0], expected)
        np.testing.assert_allclose(vector._data_full[1, 1:-1, -1], expected)
        # Check corners
        assert np.isfinite(vector._data_full[0, 0, 0])
        assert np.isfinite(vector._data_full[1, 0, 0])
        assert np.isfinite(vector._data_full[0, -1, -1])
        assert np.isfinite(vector._data_full[1, -1, -1])

        # Tensor2Field with normal BC
        if bc_name == "mixed":
            bcs_tensor = grid.get_boundary_conditions(
                {f"normal_{bc_name}": bc_value, "const": bc_const}, rank=2
            )
        else:
            bcs_tensor = grid.get_boundary_conditions(
                {f"normal_{bc_name}": bc_value}, rank=2
            )
        tensor = Tensor2Field(grid, data=np.ones((2, 2) + grid.shape))
        tensor.set_ghost_cells(bcs_tensor)
        # Check x-axis boundaries: last index=0
        np.testing.assert_allclose(tensor._data_full[:, 0, 0, 1:-1], expected)
        np.testing.assert_allclose(tensor._data_full[:, 0, -1, 1:-1], expected)
        # Check y-axis boundaries: last index=1
        np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, 0], expected)
        np.testing.assert_allclose(tensor._data_full[:, 1, 1:-1, -1], expected)
        # Check corners
        assert np.isfinite(tensor._data_full[0, 0, 0, 0])
        assert np.isfinite(tensor._data_full[1, 0, 0, 0])
        assert np.isfinite(tensor._data_full[0, 1, 0, 0])
        assert np.isfinite(tensor._data_full[1, 1, 0, 0])

