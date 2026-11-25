import tomosipo_dynamic as tsd
from tomosipo.links.base import backends


def dynamic_link(geometry, arr):
    """Wrap a (num_bins, ...) stack in the tomosipo link backend that accepts it.

    tomosipo's NumPy, PyTorch and CuPy links work for any array shape, so a
    dynamic geometry only has to supply the shape of its stacked data.
    """
    shape = geometry_shape(geometry)
    for backend in backends:
        if backend.__accepts__(arr):
            return backend(shape, arr)
    raise ValueError(f"An initial_value of class {type(arr)} is not supported for dynamic linking.")


def geometry_shape(geometry):
    g = geometry

    if tsd.geometry.is_timestackedvolume(g):
        return (g.num_bins,) + g.volume_geometry.shape
    elif tsd.geometry.is_scan(g):
        pg = next(iter(g.projection_geometries.values()))
        return (g.num_bins, g.det_shape[0], pg.shape[0], g.det_shape[1])
    else:
        raise ValueError(
            f"Geometry '{type(geometry)}' is not supported. Cannot determine if time_stacked_volume or scan geometry."
        )
