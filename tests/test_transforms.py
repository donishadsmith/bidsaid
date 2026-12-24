import numpy as np, pytest

from bidsaid.transforms import (
    convert_to_ras,
    mni_to_talairach,
    talairach_to_mni,
    transform_coordinates,
)


@pytest.mark.parametrize(
    "orientation, expected",
    [
        ("RAS", [1, 2, 3]),
        ("RAI", [1, 2, -3]),
        ("RPS", [1, -2, 3]),
        ("RPI", [1, -2, -3]),
        ("LAS", [-1, 2, 3]),
        ("LAI", [-1, 2, -3]),
        ("LPS", [-1, -2, 3]),
        ("LPI", [-1, -2, -3]),
    ],
)
def test_convert_to_ras(orientation, expected):
    converted = convert_to_ras([1, 2, 3], orientation)

    np.testing.assert_array_equal(converted, expected)
    assert converted.dtype == np.float64


@pytest.mark.parametrize(
    "transform, args",
    [
        (transform_coordinates, ("MNIPediatricAsym:cohort-1", "MNI152NLin2009cAsym")),
        (transform_coordinates, ("MNI152NLin2009cAsym", "MNIPediatricAsym:cohort-1")),
        (mni_to_talairach, ("Lancaster",)),
        (mni_to_talairach, ("Brett",)),
        (talairach_to_mni, ("Lancaster",)),
        (talairach_to_mni, ("Brett",)),
    ],
)
def test_transform_input_coordinates(transform, args):
    ras = [[-38, 22, -10], [-42, 28, 12]]
    lpi = [[38, -22, 10], [42, -28, -12]]
    voxels = [[1, 2, 3], [3, 4, 8.5]]
    affine = [
        [0, -2, 0, -34],
        [3, 0, 0, 19],
        [0, 0, 4, -22],
        [0, 0, 0, 1],
    ]
    expected = transform(ras, *args)

    np.testing.assert_allclose(transform(lpi, *args, input_orientation="LPI"), expected)
    np.testing.assert_allclose(transform(voxels, *args, affine=affine), expected)
    np.testing.assert_allclose(transform(voxels[0], *args, affine=affine), expected[0])


def test_convert_to_ras_invalid_inputs():
    with pytest.raises(ValueError, match="Unsupported orientation"):
        convert_to_ras([1, 2, 3], "ASR")

    with pytest.raises(ValueError, match="orientation"):
        convert_to_ras([1, 2, 3], "LPS", affine=np.eye(4))


def test_transform_coordinates():
    """Test for ``transform_coordinates``"""
    coordinates = [[-38, 22, -10], [25, 35, 37]]

    for cohort_id in range(1, 7):
        pediatric = f"MNIPediatricAsym:cohort-{cohort_id}"
        transformed_coordinates = transform_coordinates(
            coordinates, source=pediatric, target="MNI152NLin2009cAsym"
        )

        assert transformed_coordinates.shape == (2, 3)

        restored = transform_coordinates(
            transformed_coordinates, source="MNI152NLin2009cAsym", target=pediatric
        )

        np.testing.assert_allclose(restored, coordinates, atol=0.2, rtol=0)


@pytest.mark.parametrize(
    "method, expected",
    [
        ("Lancaster", [-36.4631, 20.2502, -4.0565]),
        ("Brett", [-37.62, 20.894392, -9.45692]),
    ],
)
def test_mni_talairach_round_trip(method, expected):
    """Test for ``mni_to_talairach`` and ``talairach_to_mni``"""
    coordinate = [-38, 22, -10]
    talairach = mni_to_talairach(coordinate, method=method)
    restored = talairach_to_mni(talairach, method=method)

    np.testing.assert_allclose(talairach, expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(restored, coordinate, atol=1e-10, rtol=0)


@pytest.mark.parametrize("method", ["Lancaster", "Brett"])
def test_transform_multiple_coordinates(method):
    """Test coordinates above, below and at the anterior commissure."""
    coordinates = np.array([[10, 45, 1], [-38, 22, -10], [0, 0, 0]])
    talairach = mni_to_talairach(coordinates, method=method)
    restored = talairach_to_mni(talairach, method=method)

    np.testing.assert_allclose(restored, coordinates, atol=1e-10, rtol=0)
