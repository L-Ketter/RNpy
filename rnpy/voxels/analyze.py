import numpy as np
from numba import njit
from skimage import measure

def get_neighbor_ids(arr, periodic=[True, True, True]):
    """
    Get the neighbor ids for each voxel in the voxel structure.
    Note: If non-periodic boundary conditions are used, the boundary voxels get assigned a unique id that is +1
    higher than the maximum id in the voxel structure.

    Parameters
    ----------
    periodic : list of bool, optional
        A list of three boolean values indicating whether periodic boundaries
        are considered in the x, y, and z directions, respectively. Default is [True, True, True].

    Returns
    -------
    nbr_ids : np.ndarray
        An array of the same shape as the voxel structure with an additional dimension of size 6.
        The last dimension contains the neighbor ids in the order of +x, -x, +y, -y, +z, -z.
        When no periodic boundaries are considered, the neighbor ids at the boundaries will be the constant_values.
    """
    padding = tuple((1, 1) if not p else (0, 0) for p in periodic)
    slicing = tuple(slice(1, -1) if not p else slice(None) for p in periodic)
    struc = np.pad(
        arr,
        pad_width=padding,
        mode='constant',
        constant_values = arr.max()+1
    )
    shifts = [
        (-1, 0, 0), (1, 0, 0), # +x, -x
        (0, -1, 0), (0, 1, 0), # +y, -y
        (0, 0, -1), (0, 0, 1)  # +z, -z
    ]
    nbrs = [np.roll(struc, shift, axis=(0, 1, 2)) for shift in shifts]
    nbr_ids = np.stack(nbrs, axis=-1)
    return nbr_ids[slicing]

@njit
def surf_analysis_by_counts(arr, nbrs):
    nx, ny, nz = arr.shape
    bdry_val = nbrs.max()
    surf_areas = np.zeros((arr.max()+1, arr.max()+1))
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                val = arr[i,j,k]
                for nbr in nbrs[i,j,k]:
                    if nbr == val or nbr == bdry_val:
                        continue
                    surf_areas[val, nbr] += 1
    return surf_areas

def analyze_phase_by_env(arr, surf_method='counting'):
    """
    Analyze the voxel structure to determine the number of voxels and surface area contacts for each phase.
    Note: Contacts with the boundaries are ignored. Only internal interfaces are considered.

    Parameters
    ----------
    arr : np.ndarray
        The voxel structure array.
    surf_method : str, optional
        The method to use for surface analysis. Options are 'counting' or 'marching_cubes'.
        Note if 'marching_cubes' is used, the surface area fractions can be determined
        for two- or three-phase systems only.
        Default is 'counting'.

    Returns
    -------
    results : dict
        Dictionary containing analysis results for each phase. Each entry contains:
            - "num_vox": Number of voxels of the phase.
            - "num_surf": Number of surface voxels in contact with other phases.
            - "spec_surf": Specific surface area per volume
                          (surface area of the phase divided by analyzed volume)
            - "surf_ids": Array of unique surface ids.
            - "surf_fracs": Array of surface area fractions in contact with other phases for each unique surface id.
    """
    ids, num_vox = np.unique(arr, return_counts=True)
    n = len(ids)
    results = {}
    for i, id_x in enumerate(ids):
        results[id_x] = {}
        results[id_x]['ids'] = ids
        results[id_x]['num_vox'] = num_vox[i]

    if surf_method == 'counting':
        nbrs = get_neighbor_ids(arr, periodic=[False, False, False])
        surf_areas = surf_analysis_by_counts(arr, nbrs)
        for id_x in ids:
            num_surf = surf_areas[id_x,:].sum()
            if num_surf > 0:
                surf_fracs = surf_areas[id_x,:] / num_surf
            else:
                surf_fracs = np.zeros(n)
            results[id_x]['num_surf'] = num_surf
            results[id_x]['spec_surf'] = num_surf / arr.size
            results[id_x]['surf_fracs'] = surf_fracs

    elif surf_method == 'marching_cubes':
        surf_areas = []
        for id_x in ids:
            verts, faces, _, _ = measure.marching_cubes(
                (arr==id_x).astype(float),
                level=0.5,
                spacing=(1, 1, 1)
            )
            area_id_x = measure.mesh_surface_area(verts, faces)
            surf_areas.append(area_id_x)
        if n == 2:
            s_01 = surf_areas[0]
            inter = np.array([
                [0, s_01],
                [s_01, 0]
            ])
        if n == 3:
            s_01 = (surf_areas[0]+surf_areas[1]-surf_areas[2]) / 2
            s_02 = (surf_areas[0]+surf_areas[2]-surf_areas[1]) / 2
            s_12 = (surf_areas[1]+surf_areas[2]-surf_areas[0]) / 2
            inter = np.array([
                [0, s_01, s_02],
                [s_01, 0, s_12],
                [s_02, s_12, 0]
            ])
        for i, id_x in enumerate(ids):
            num_surf = surf_areas[i]
            results[id_x]['num_surf'] = num_surf
            results[id_x]['spec_surf'] = num_surf / np.prod((np.array(arr.shape)-1))
            if n == 2 or n == 3:
                if surf_areas[i] > 0:
                    results[id_x]['surf_fracs'] = inter[i] / num_surf
                else:
                    results[id_x]['surf_fracs'] = np.zeros(n)
    return results
