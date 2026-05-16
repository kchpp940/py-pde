"""Test script to verify numba backend ghost cell setter issue with high rank tensors."""
import numpy as np
from pde.grids.cartesian import CartesianGrid
from pde.grids.boundaries.axes import BoundariesList
from pde.backends import get_backend


def test_numba_ghost_cell_setter_rank2():
    """Test that numba ghost cell setter handles rank=2 tensors correctly."""
    grid = CartesianGrid([[0, 1], [0, 1]], shape=[4, 4])
    dim = grid.dim
    
    # Create rank=2 tensor field with ghost cells: shape (dim, dim, nx+2, ny+2)
    shape_full = (dim, dim) + grid._shape_full
    data_full = np.zeros(shape_full)
    
    # Fill interior with test values
    data_full[:, :, 1:-1, 1:-1] = np.arange(dim * dim).reshape(dim, dim, 1, 1)
    
    # Create Normal Dirichlet boundary conditions
    bcs = BoundariesList.from_data(["normal_dirichlet", "normal_dirichlet"], grid=grid, rank=2)
    
    # Test the boundary condition: first component = 5 on lower x boundary
    bc_value = np.zeros(dim)
    bc_value[0] = 5.0  # normal component
    bcs[0].low.args = {"value": bc_value}
    
    print("Initial data (first tensor component, all spatial points):")
    print("Shape:", data_full.shape)
    print("First tensor component [:, :, 0, :] (ghost cell row x=0):")
    print(data_full[:, :, 0, :])
    
    # Apply boundary conditions using local.py's set_ghost_cells (correct implementation)
    data_full_python = data_full.copy()
    bcs.set_ghost_cells(data_full_python)
    
    print("\nAfter Python set_ghost_cells:")
    print("First tensor component [:, :, 0, :]:")
    print(data_full_python[:, :, 0, :])
    
    # Now test numba backend's ghost cell setter
    numba_backend = get_backend("numba")
    set_ghost_cells_numba = numba_backend.make_ghost_cell_setter(bcs)
    
    data_full_numba = data_full.copy()
    set_ghost_cells_numba(data_full_numba)
    
    print("\nAfter Numba set_ghost_cells:")
    print("First tensor component [:, :, 0, :]:")
    print(data_full_numba[:, :, 0, :])
    
    # Check results
    print("\n" + "="*60)
    print("Comparison:")
    print(f"Python implementation - [:, 0, 0, 1] = {data_full_python[:, 0, 0, 1]}")
    print(f"Numba implementation - [:, 0, 0, 1] = {data_full_numba[:, 0, 0, 1]}")
    print(f"Expected: first component should be 5 (2*5 - interior_value)")
    print(f"Interior value at [:, :, 1, 1] = {data_full[:, :, 1, 1]}")
    
    # The expected value for ghost cell is 2*bc - interior
    # For normal_dirichlet: ghost_value = 2*bc_value - interior_value
    expected_ghost = 2 * bc_value[0] - data_full[0, 0, 1, 1]
    print(f"\nExpected ghost value for component (0,0): {expected_ghost}")
    print(f"Python result: {data_full_python[0, 0, 0, 1]}")
    print(f"Numba result: {data_full_numba[0, 0, 0, 1]}")
    
    # Check which tensor index was modified
    print("\nChecking which tensor indices were modified:")
    for i in range(dim):
        for j in range(dim):
            if data_full_numba[i, j, 0, 1] != data_full[i, j, 0, 1]:
                print(f"  Modified [{i}, {j}]: {data_full[i, j, 0, 1]} -> {data_full_numba[i, j, 0, 1]}")
    
    # The bug: numba modifies [:, axis] instead of [axis, :]
    print("\nThe bug: Numba should modify [0, :] (first tensor index = axis 0)")
    print("But it actually modifies [:, 0] (second tensor index = axis 0)")


if __name__ == "__main__":
    test_numba_ghost_cell_setter_rank2()
