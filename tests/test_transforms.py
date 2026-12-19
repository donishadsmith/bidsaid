import numpy as np, pytest

from bidsaid.transforms import (
    mni_to_talairach,
    talairach_to_mni,
    transform_coordinates,
)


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
