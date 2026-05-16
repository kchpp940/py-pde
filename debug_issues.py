import numpy as np
from pde import UnitGrid, Tensor2Field, VectorField

# Debug Tensor2Field
print('Debug Tensor2Field:')
grid = UnitGrid([4, 4], periodic=False)
tensor_data = np.ones((2, 2) + grid.shape)
tensor = Tensor2Field(grid, data=tensor_data)
bcs_tensor = grid.get_boundary_conditions({'normal_value': 5}, rank=2)
tensor.set_ghost_cells(bcs_tensor)

# Find non-finite values
non_finite = ~np.isfinite(tensor._data_full)
print('  Non-finite positions:', np.argwhere(non_finite))
print('  _data_full shape:', tensor._data_full.shape)
print('  T[0,0,0,0]:', tensor._data_full[0, 0, 0, 0])
print('  T[0,1,0,0]:', tensor._data_full[0, 1, 0, 0])
print('  T[1,0,0,0]:', tensor._data_full[1, 0, 0, 0])
print('  T[1,1,0,0]:', tensor._data_full[1, 1, 0, 0])

# Debug curvature BC
print('\nDebug normal_curvature:')
data = np.zeros((2,) + grid.shape)
data[0] = np.arange(4 * 4).reshape(4, 4) + 1
data[1] = np.arange(4 * 4).reshape(4, 4) + 10
vector3 = VectorField(grid, data=data.copy())
print('  Before BC:')
print('    v[0,0,1:5] (ghost):', vector3._data_full[0, 0, 1:5])
print('    v[0,1,1:5] (adjacent 1):', vector3._data_full[0, 1, 1:5])
print('    v[0,2,1:5] (adjacent 2):', vector3._data_full[0, 2, 1:5])

bcs3 = grid.get_boundary_conditions({'normal_curvature': 0}, rank=1)
bc = bcs3[0][0]
print('  BC type:', bc.__class__.__name__)
print('  BC normal:', bc.normal)
print('  BC upper:', bc.upper)
print('  BC axis:', bc.axis)

vector3.set_ghost_cells(bcs3)
print('  After BC:')
print('    v[0,0,1:5] (ghost):', vector3._data_full[0, 0, 1:5])
print('  For curvature=0: ghost = 2*adj1 - adj2 = 2*[1,2,3,4] - [5,6,7,8] = [-3,-2,-1,0]')
