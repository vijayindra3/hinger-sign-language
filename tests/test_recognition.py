import pytest

from hinger.models.knn import KNN
from hinger.models.pca_model import PCAModel
from hinger.vision import sign_reader
from hinger.vision.extract_landmarks import load_detector


@pytest.fixture(scope="module")
def recognise():
    detector, model = None, None

    def run(path):
        nonlocal detector, model
        if model is None:
            detector, model = load_detector(), sign_reader.load_model()
        return sign_reader.predict_letter(model, sign_reader.image_to_features(detector, path))

    return run


@pytest.mark.parametrize("letter", "ABCLY")
def test_demo_photo_is_recognised(recognise, letter):
    assert recognise(f"data/demo/{letter}.jpg") == letter


def test_knn_separates_two_groups():
    model = KNN(k=3).fit([[0, 0], [0, 1], [5, 5], [5, 6]], ["A", "A", "B", "B"])
    assert model.predict([[0, 0.5], [5, 5.5]]) == ["A", "B"]


def test_pca_model_separates_two_groups():
    rows = [[0, 0, 0], [0, 1, 0], [5, 5, 5], [5, 6, 5]]
    model = PCAModel(KNN(k=3), n_components=2).fit(rows, ["A", "A", "B", "B"])
    assert model.predict([[0, 0.5, 0], [5, 5.5, 5]]) == ["A", "B"]
