import numpy as np
from pde import UnitGrid, VectorField, Tensor2Field, ScalarField

def test_boundary_signs_and_components():
    """Test boundary signs, normal component selection, and broadcasting."""
    grid = UnitGrid([4, 4], periodic=False)

    print("=== Test 1: VectorField normal_value BC ===")
    data = np.zeros((2,) + grid.shape)
    data[0] = np.arange(4 * 4).reshape(4, 4) + 1
    data[1] = np.arange(4 * 4).reshape(4, 4) + 10
    vector = VectorField(grid, data=data)

    bcs = grid.get_boundary_conditions({"normal_value": 5}, rank=1)
    vector.set_ghost_cells(bcs)

    print("  Lower x-axis (axis=0) boundary:")
    print("    x-component at lower ghost:", vector._data_full[0, 0, 1:5])
    print("    Expected: 2*5 - adjacent = 2*5 - [1,2,3,4 = [9,8,7,6]")
    print("    y-component at lower ghost:", vector._data_full[1, 0, 1:5])
    print("    Expected: unchanged (not normal component)")
    print()

    print("  Upper x-axis (axis=0) boundary:")
    print("    x-component at upper ghost:", vector._data_full[0, 5, 1:5])
    print("    Expected: 2*5 - adjacent = 2*5 - [13,14,15,16] = [-3,-4,-5,-6]")
    print("    y-component at upper ghost:", vector._data_full[1, 5, 1:5])
    print()

    print("  Lower y-axis (axis=1) boundary:")
    print("    y-component at lower ghost:", vector._data_full[1, 1:5, 0])
    print("    Expected: 2*5 - adjacent = 2*5 - [10,14,18,22] = [0,-4,-8,-12]")
    print("    x-component at lower ghost:", vector._data_full[0, 1:5, 0])
    print()

    print("  Upper y-axis (axis=1) boundary:")
    print("    y-component at upper ghost:", vector._data_full[1, 1:5, 5])
    print("    Expected: 2*5 - adjacent = 2*5 - [13,17,21,25] = [-3,-7,-11,-15]")
    print("    x-component at upper ghost:", vector._data_full[0, 1:5, 5])
    print()

    print("=== Test 2: VectorField normal_derivative BC ===")
    vector2 = VectorField(grid, data=data.copy())
    bcs2 = grid.get_boundary_conditions({"normal_derivative": 2}, rank=1)
    vector2.set_ghost_cells(bcs2)

    print("  Lower x-axis (axis=0) boundary:")
    print("    x-component at lower ghost:", vector2._data_full[0, 0, 1:5])
    print("    Expected: adjacent + derivative*dx = [1,2,3,4] + 2 = [3,4,5,6]")
    print("  Upper x-axis (axis=0) boundary:")
    print("    x-component at upper ghost:", vector2._data_full[0, 5, 1:5])
    print("    Expected: adjacent + derivative*dx = [13,14,15,16] + 2 = [15,16,17,18]")
    print()

    print("=== Test 3: Tensor2Field normal_value BC ===")
    tensor_data = np.zeros((2, 2) + grid.shape)
    for i in range(2):
        for j in range(2):
            tensor_data[i, j] = np.arange(4 * 4).reshape(4, 4) + 100*i + 10*j + 1
    tensor = Tensor2Field(grid, data=tensor_data)

    bcs_tensor = grid.get_boundary_conditions({"normal_value": 5}, rank=2)
    tensor.set_ghost_cells(bcs_tensor)

    print("  Lower x-axis (axis=0) boundary, last index=0:")
    print("    T[:,0,0,1:5]:", tensor._data_full[:, 0, 0, 1:5])
    print("    Expected: 2*5 - adjacent[:,0,1,1:5]")
    print("  Lower y-axis (axis=1) boundary, last index=1:")
    print("    T[:,1,1:5,0]:", tensor._data_full[:, 1, 1:5, 0])
    print("    Expected: 2*5 - adjacent[:,1,1:5,1]")

    print("\n=== Test 4: Check corners ===")
    print("  All values finite:", np.all(np.isfinite(vector._data_full)))
    print("  All values finite tensor:", np.all(np.isfinite(tensor._data_full)))

if __name__ == "__main__":
    test_boundary_signs_and_components()
