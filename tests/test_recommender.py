from src.recommender import recommend_artists

def test_should_return_recommendations():
    recommendations = recommend_artists(1)

    assert len(recommendations) > 0


def test_should_return_maximum_top_n_results():
    recommendations = recommend_artists(1, top_n=2)

    assert len(recommendations) <= 2


def test_should_raise_error_for_invalid_user():
    try:
        recommend_artists(999)
        assert False
    except ValueError:
        assert True