from functools import lru_cache
from importlib.resources import files, as_file
from typing import Literal

import numpy as np
from nibabel.affines import apply_affine
from numpy.typing import NDArray, ArrayLike
from scipy.ndimage import map_coordinates

from .io import load_nifti

Space = Literal[
    "MNIPediatricAsym:cohort-1",
    "MNIPediatricAsym:cohort-2",
    "MNIPediatricAsym:cohort-3",
    "MNIPediatricAsym:cohort-4",
    "MNIPediatricAsym:cohort-5",
    "MNIPediatricAsym:cohort-6",
    "MNI152NLin2009cAsym",
]

Method = Literal["Lancaster", "Brett"]

_SHIFT_MAPS = {
    (f"MNIPediatricAsym:cohort-{cohort_id}", "MNI152NLin2009cAsym"): (
        f"tpl-MNIPediatricAsym_cohort-{cohort_id}_res-2_to-MNI152NLin2009cAsym_desc-shift.nii.gz"
    )
    for cohort_id in range(1, 7)
}

_SHIFT_MAPS.update(
    {
        ("MNI152NLin2009cAsym", f"MNIPediatricAsym:cohort-{cohort_id}"): (
            f"tpl-MNI152NLin2009cAsym_res-2_to-MNIPediatricAsym_cohort-{cohort_id}_desc-shift.nii.gz"
        )
        for cohort_id in range(1, 7)
    }
)

_ICBM_OTHER = np.array(
    [
        [0.9357, 0.0029, -0.0072, -1.0423],
        [-0.0065, 0.9396, -0.0726, -1.3940],
        [0.0103, 0.0752, 0.8967, 3.6475],
        [0.0000, 0.0000, 0.0000, 1.0000],
    ]
)
_TALAIRACH_TO_MNI = np.linalg.inv(_ICBM_OTHER)

_ROTATION = np.array(
    [
        [1.0000, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.9988, 0.0500, 0.0000],
        [0.0000, -0.0500, 0.9988, 0.0000],
        [0.0000, 0.0000, 0.0000, 1.0000],
    ]
)
_UNROTATE = np.linalg.inv(_ROTATION)


def _validate_coordinates(coordinates: ArrayLike) -> NDArray[np.float64]:
    coordinates = np.asarray(coordinates, dtype=np.float64)

    if coordinates.ndim not in (1, 2) or coordinates.shape[-1] != 3:
        raise ValueError("Coordinates must have shape (3,) or (n_coordinates, 3).")

    if not np.isfinite(coordinates).all():
        raise ValueError("Coordinates must be finite.")

    return coordinates


def _brett_scale(coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.where(
        coordinates[..., 2:3] < 0,
        [0.99, 0.97, 0.84],
        [0.99, 0.97, 0.92],
    )


# eventually find a decent storage location since OSF no longer accepts uploads
@lru_cache(maxsize=6)
def _load_shift_map(
    filename: str,
) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    with as_file(files("bidsaid") / "data" / filename) as path:
        nifti_img = load_nifti(path)
        data = nifti_img.get_fdata(dtype=np.float32)

    data.flags.writeable = False

    return data, np.linalg.inv(nifti_img.affine)


def transform_coordinates(
    coordinates: ArrayLike,
    source: Space,
    target: Space,
) -> NDArray[np.float64]:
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

    source : :obj:`Literal["MNIPediatricAsym:cohort-1", "MNIPediatricAsym:cohort-2", "MNIPediatricAsym:cohort-3", "MNIPediatricAsym:cohort-4", "MNIPediatricAsym:cohort-5", "MNIPediatricAsym:cohort-6", "MNI152NLin2009cAsym"]`
        The template space that ``coordinates`` are currently in.

    target : :obj:`Literal["MNIPediatricAsym:cohort-1", "MNIPediatricAsym:cohort-2", "MNIPediatricAsym:cohort-3", "MNIPediatricAsym:cohort-4", "MNIPediatricAsym:cohort-5", "MNIPediatricAsym:cohort-6", "MNI152NLin2009cAsym"]`
        The template space to transform ``coordinates`` to.

    Returns
    -------
    NDArray[np.float64]
        The coordinates in the ``target`` space (mm). Has the same shape as ``coordinates``.

    Note
    ----
    Coordinates can be transformed in either direction between ``MNI152NLin2009cAsym`` and one ``MNIPediatricAsym`` cohort. Direct
    transformations between pediatric cohorts are not supported. The cohorts are cohort-1 (4.5-18.5 years), cohort-2 (4.5-8.5 years),
    cohort-3 (7-11 years), cohort-4 (7.5-13.5 years), cohort-5 (10-14 years), and cohort-6 (13-18.5 years).

    Each shift map is sampled on the 2 mm grid of the source template. Shifts in RAS millimeters are interpolated linearly and added to
    the source coordinates. The maps extend two voxels beyond the brain mask to support interpolation near its edges. Coordinates outside the image grid are returned unchanged. Check brain coverage
    separately when using coordinates near a template boundary.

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
    if (source, target) not in _SHIFT_MAPS:
        raise NotImplementedError(
            f"The following combination is not supported: source={source}, target={target}"
        )

    coordinates = _validate_coordinates(coordinates)
    data, inverse_affine = _load_shift_map(_SHIFT_MAPS[(source, target)])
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


def mni_to_talairach(
    coordinates: ArrayLike, method: Method = "Lancaster"
) -> NDArray[np.float64]:
    """
    Transform MNI Coordinates to Talairach Space.

    Estimates the corresponding Talairach coordinates using the Lancaster or Brett method.

    Parameters
    ----------
    coordinates : :obj:`ArrayLike`
        A single MNI coordinate with shape (3,) or multiple coordinates with shape
        (n_coordinates, 3) in RAS millimeters.

    method : :obj:`Literal["Lancaster", "Brett"]`, default="Lancaster"
        "Lancaster" applies the pooled ``icbm_other2tal`` affine. "Brett" scales the
        coordinates above and below the anterior commissure before rotating them.

    Returns
    -------
    NDArray[np.float64]
        The estimated Talairach coordinates in RAS millimeters. Has the same shape as
        ``coordinates``.

    Note
    ----
    Both methods are approximate. The `Lancaster transform <https://brainmap.org/icbm2tal/>`_
    uses the pooled SPM2 and FSL coefficients. The `Brett transform <https://github.com/fieldtrip/fieldtrip/blob/master/private/mni2tal.m>`_
    uses separate scaling and rotation matrices to retain precision.

    Example
    -------
    >>> from bidsaid.transforms import mni_to_talairach
    >>> mni_to_talairach([-38, 22, -10]).round(2)
    array([-36.46,  20.25,  -4.06])
    """
    coordinates = _validate_coordinates(coordinates)

    if method == "Lancaster":
        return apply_affine(_ICBM_OTHER, coordinates)

    if method == "Brett":
        scaled = coordinates * _brett_scale(coordinates)

        return apply_affine(_ROTATION, scaled)

    raise ValueError("Method must be 'Lancaster' or 'Brett'.")


def talairach_to_mni(
    coordinates: ArrayLike, method: Method = "Lancaster"
) -> NDArray[np.float64]:
    """
    Transform Talairach Coordinates to MNI Space.

    Estimates the corresponding MNI coordinates using the Lancaster or Brett method.

    Parameters
    ----------
    coordinates : :obj:`ArrayLike`
        A single Talairach coordinate with shape (3,) or multiple coordinates with shape
        (n_coordinates, 3) in RAS millimeters.

    method : :obj:`Literal["Lancaster", "Brett"]`, default="Lancaster"
        "Lancaster" applies the inverse of the pooled ``icbm_other2tal`` affine. "Brett"
        reverses the rotation before determining the scale above or below the anterior
        commissure.

    Returns
    -------
    NDArray[np.float64]
        The estimated MNI coordinates in RAS millimeters. Has the same shape as
        ``coordinates``.

    Note
    ----
    Both the `Lancaster <https://brainmap.org/icbm2tal/>`_ and `Brett <https://github.com/fieldtrip/fieldtrip/blob/master/private/tal2mni.m>`_
    methods provide approximate MNI coordinates. Check the intended MNI template before using the coordinates with ``transform_coordinates``.

    Example
    -------
    >>> from bidsaid.transforms import talairach_to_mni
    >>> talairach_to_mni([[-38, 22, -10], [25, 35, 37]]).shape
    (2, 3)
    """
    coordinates = _validate_coordinates(coordinates)

    if method == "Lancaster":
        return apply_affine(_TALAIRACH_TO_MNI, coordinates)

    if method == "Brett":
        unrotated = apply_affine(_UNROTATE, coordinates)

        return unrotated / _brett_scale(unrotated)

    raise ValueError("Method must be 'Lancaster' or 'Brett'.")


__all__ = ["transform_coordinates", "mni_to_talairach", "talairach_to_mni"]
