import numpy as np
from pde import UnitGrid, VectorField, Tensor2Field, ScalarField

# Test 1: VectorField normal_value
print('Test 1: VectorField normal_value')
grid = UnitGrid([4, 4], periodic=False)
data = np.zeros((2,) + grid.shape)
data[0] = np.arange(4 * 4).reshape(4, 4) + 1
data[1] = np.arange(4 * 4).reshape(4, 4) + 10
vector = VectorField(grid, data=data)
bcs = grid.get_boundary_conditions({'normal_value': 5}, rank=1)
vector.set_ghost_cells(bcs)
print('  Lower x:', vector._data_full[0, 0, 1:5])
print('  Expected: [9, 8, 7, 6]')
print('  Upper x:', vector._data_full[0, 5, 1:5])
print('  Expected: [-3, -4, -5, -6]')
print('  All finite:', np.all(np.isfinite(vector._data_full)))

# Test 2: VectorField normal_derivative
print('\nTest 2: VectorField normal_derivative')
vector2 = VectorField(grid, data=data.copy())
bcs2 = grid.get_boundary_conditions({'normal_derivative': 2}, rank=1)
vector2.set_ghost_cells(bcs2)
print('  Lower x:', vector2._data_full[0, 0, 1:5])
print('  Expected: [3, 4, 5, 6]')
print('  Upper x:', vector2._data_full[0, 5, 1:5])
print('  Expected: [15, 16, 17, 18]')
print('  All finite:', np.all(np.isfinite(vector2._data_full)))

# Test 3: Tensor2Field normal_value
print('\nTest 3: Tensor2Field normal_value')
tensor_data = np.ones((2, 2) + grid.shape)
tensor = Tensor2Field(grid, data=tensor_data)
bcs_tensor = grid.get_boundary_conditions({'normal_value': 5}, rank=2)
tensor.set_ghost_cells(bcs_tensor)
print('  Lower x, T[:,0,0,1:5]:', tensor._data_full[:, 0, 0, 1:5])
print('  Expected: [[9,9,9,9], [9,9,9,9]]')
print('  All finite:', np.all(np.isfinite(tensor._data_full)))

# Test 4: ScalarField value
print('\nTest 4: ScalarField value')
scalar = ScalarField(grid, data=np.ones(grid.shape))
bcs_scalar = grid.get_boundary_conditions({'value': 2})
scalar.set_ghost_cells(bcs_scalar)
print('  Lower x:', scalar._data_full[0, 1:5])
print('  Expected: [3, 3, 3, 3]')
print('  All finite:', np.all(np.isfinite(scalar._data_full)))

# Test 5: VectorField normal_curvature
print('\nTest 5: VectorField normal_curvature')
vector3 = VectorField(grid, data=data.copy())
bcs3 = grid.get_boundary_conditions({'normal_curvature': 0}, rank=1)
vector3.set_ghost_cells(bcs3)
print('  Lower x:', vector3._data_full[0, 0, 1:5])
print('  Expected: [1, 2, 3, 4] (extrapolation)')
print('  All finite:', np.all(np.isfinite(vector3._data_full)))

# Test 6: Mixed BC
print('\nTest 6: VectorField normal_mixed')
vector4 = VectorField(grid, data=np.ones((2,) + grid.shape))
bcs4 = grid.get_boundary_conditions({'normal_mixed': 1, 'const': 3}, rank=1)
vector4.set_ghost_cells(bcs4)
expected = (2 * 1 * 3 + (2 - 1 * 1) * 1) / (1 * 1 + 2)
print('  Lower x:', vector4._data_full[0, 0, 1:5])
print('  Expected:', [expected, expected, expected, expected])
print('  All finite:', np.all(np.isfinite(vector4._data_full)))

print('\nAll tests completed!')
