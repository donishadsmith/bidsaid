from functools import lru_cache
from importlib.resources import files, as_file
from typing import Literal

import numpy as np
from nibabel import Nifti1Image
from nibabel.affines import apply_affine
from numpy.typing import NDArray, ArrayLike
from scipy.ndimage import map_coordinates

from .io import load_nifti

Space = Literal["MNIPediatricAsym:cohort-1", "MNI152NLin2009cAsym"]


@lru_cache(maxsize=1)
def _load_shift_map(resource) -> tuple[Nifti1Image, NDArray]:
    with as_file(resource) as path:
        nifti_img = load_nifti(path)
        data = nifti_img.get_fdata(dtype=np.float32)

    data.flags.writeable = False

    return data, np.linalg.inv(nifti_img.affine)


def transform_coordinates(
    coordinates: ArrayLike,
    source: Space,
    target: Space,
) -> NDArray[np.floating]:
    """
    Transform Coordinates Between Template Spaces.

    Transforms real-world (mm) coordinates in the ``source`` space to the ``target`` space using a shift map derived from
    an ANTs SyN registration between the T1w templates of the two spaces. Each coordinate is converted to the voxel space
    of the shift map, and the shift stored at that location is added to the original coordinate.

    Parameters
    ----------
    coordinates : :obj:`ArrayLike`
        A single coordinate with shape (3,) or multiple coordinates with shape (n_coordinates, 3). Coordinates must be
        in real-world space (mm) with RAS orientation.

    source : :obj:`Literal["MNIPediatricAsym:cohort-1", "MNI152NLin2009cAsym"]`
        The template space that ``coordinates`` are currently in.

    target : :obj:`Literal["MNIPediatricAsym:cohort-1", "MNI152NLin2009cAsym"]`
        The template space to transform ``coordinates`` to.

    Returns
    -------
    NDArray[np.floating]
        The coordinates in the ``target`` space (mm). Has the same shape as ``coordinates``.

    Note
    ----
    Currently, only transforming from "MNIPediatricAsym:cohort-1" (cohort 1, 4.5-18.5 years) to "MNI152NLin2009cAsym" is
    supported. The shift map has a 2mm resolution and a median shift of approximately 1.7mm within the brain.
    Coordinates outside of the pediatric template's brain are returned unchanged.

    Example
    -------
    >>> from bidsaid.transforms import transform_coordinates
    >>> coordinates = [[-38, 22, -10], [25, 35, 37]]
    >>> transformed_coordinates = transform_coordinates(
    ...     coordinates, source="MNIPediatricAsym:cohort-1", target="MNI152NLin2009cAsym"
    ... )
    >>> transformed_coordinates.shape
    (2, 3)
    """
    match (source, target):
        case ("MNIPediatricAsym:cohort-1", "MNI152NLin2009cAsym"):
            data, inverse_affine = _load_shift_map(
                files("bidsaid")
                / "data"
                / "tpl-MNIPediatricAsym_cohort-1_res-2_to-MNI152NLin2009cAsym_desc-shift.nii.gz"
            )
        case _:
            raise NotImplementedError(
                f"The following combination is not supported: source={source}, target={target}"
            )

    coordinates = np.asarray(coordinates, dtype=float)
    assert (
        coordinates.shape[-1] == 3
    ), "`coordinates` must have shape (3,) or (n_coordinates, 3)."
    points = np.atleast_2d(coordinates)

    voxel_indices = apply_affine(inverse_affine, points).T
    shifts = np.stack(
        [
            map_coordinates(
                data[..., axis], voxel_indices, order=1, mode="constant", cval=0.0
            )
            for axis in range(3)
        ],
        axis=-1,
    )

    return (points + shifts).reshape(coordinates.shape)
