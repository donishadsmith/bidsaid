from bidsaid.transforms import transform_coordinates


def test_transform_coordinates():
    """Test for ``transform_coordinates``"""
    coordinates = [[-38, 22, -10], [25, 35, 37]]

    for cohort_id in range(1, 7):
        transformed_coordinates = transform_coordinates(
            coordinates,
            source=f"MNIPediatricAsym:cohort-{cohort_id}",
            target="MNI152NLin2009cAsym",
        )

        assert transformed_coordinates.shape == (2, 3)
