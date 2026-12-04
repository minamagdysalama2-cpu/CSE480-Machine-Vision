import numpy as np
import pytest

from src.features.color_features import extract_color_features, get_color_feature_names
from src.features.lbp_features import extract_lbp_features, get_lbp_feature_names
from src.features.glcm_features import extract_glcm_features, get_glcm_feature_names
from src.features.hog_features import (
    extract_hog_components,
    extract_hog_features,
    get_hog_feature_names,
)


@pytest.fixture
def sample_images():
    rng = np.random.default_rng(42)
    img1 = rng.uniform(0.0, 1.0, size=(128, 128, 3)).astype(np.float32)
    img2 = np.zeros((128, 128, 3), dtype=np.float32)
    img3 = np.tile(np.linspace(0, 1, 128, dtype=np.float32)[:, None, None], (1, 128, 3))
    return img1, img2, img3


def test_color_features(sample_images):
    img1, img2, _ = sample_images
    v1 = extract_color_features(img1)
    v1_repeat = extract_color_features(img1)
    v2 = extract_color_features(img2)

    assert v1.ndim == 1
    assert v1.shape == (108,)
    assert len(get_color_feature_names()) == 108
    assert np.all(np.isfinite(v1))
    assert np.all(np.isfinite(v2))
    assert np.allclose(v1, v1_repeat)
    assert np.isclose(v1[24:].sum(), 4.0, atol=1e-6)


def test_lbp_features(sample_images):
    img1, img2, _ = sample_images
    v1 = extract_lbp_features(img1)
    v2 = extract_lbp_features(img2)

    assert v1.ndim == 1
    assert v1.shape == (170,)
    assert len(get_lbp_feature_names()) == 170
    assert np.all(np.isfinite(v1))
    assert np.all(v1 >= 0.0)
    assert np.allclose(v1, extract_lbp_features(img1))
    assert np.isclose(v1.sum(), 17.0, atol=1e-6)
    assert np.isclose(v2.sum(), 17.0, atol=1e-6)


def test_glcm_features(sample_images):
    img1, img2, _ = sample_images
    v1 = extract_glcm_features(img1)
    v2 = extract_glcm_features(img2)
    dark_u8 = np.ones((64, 64), dtype=np.uint8)
    v_dark = extract_glcm_features(dark_u8)

    assert v1.ndim == 1
    assert v1.shape == (40,)
    assert len(get_glcm_feature_names()) == 40
    assert np.all(np.isfinite(v1))
    assert np.all(np.isfinite(v2))
    assert np.all(np.isfinite(v_dark))
    assert np.isclose(v_dark[0], 0.0)
    assert np.allclose(v1, extract_glcm_features(img1))


@pytest.mark.parametrize(
    "res,expected_block_dim,expected_total_dim",
    [
        ((128, 128), 1764, 1782),
        ((96, 96), 900, 918),
        ((64, 64), 324, 342),
    ],
)
def test_hog_multi_resolution(res, expected_block_dim, expected_total_dim):
    rng = np.random.default_rng(123)
    img = rng.uniform(0.0, 1.0, size=(res[0], res[1], 3)).astype(np.float32)
    comps = extract_hog_components(img)
    v = extract_hog_features(img)

    assert comps["hog_block"].shape == (expected_block_dim,)
    assert comps["hog_pooled"].shape == (18,)
    assert v.shape == (expected_total_dim,)
    assert len(get_hog_feature_names(res)) == expected_total_dim
    assert np.all(np.isfinite(v))


def test_batch_ordering_and_determinism(sample_images):
    batch = list(sample_images)
    extracted = [
        np.concatenate([
            extract_color_features(im),
            extract_lbp_features(im),
            extract_glcm_features(im),
            extract_hog_features(im),
        ])
        for im in batch
    ]
    mat = np.vstack(extracted)
    assert mat.shape == (3, 2100)
    assert np.all(np.isfinite(mat))
    for i, im in enumerate(batch):
        single = np.concatenate([
            extract_color_features(im),
            extract_lbp_features(im),
            extract_glcm_features(im),
            extract_hog_features(im),
        ])
        assert np.allclose(mat[i], single)


class _FakeKMeans:
    n_clusters = 3

    def predict(self, descriptors):
        return np.arange(len(descriptors), dtype=np.int64) % self.n_clusters


def test_empty_bovw_histogram(monkeypatch):
    import src.features.bovw_features as bovw

    monkeypatch.setattr(
        bovw,
        "sift_descriptors",
        lambda image, max_descriptors_per_image=None: np.empty((0, 128), dtype=np.float32),
    )
    histogram = bovw.compute_bovw_histogram(
        np.zeros((8, 8, 3), dtype=np.uint8),
        _FakeKMeans(),
    )
    assert histogram.shape == (3,)
    assert np.all(histogram == 0)


def test_bovw_histogram_is_l1_normalized(monkeypatch):
    import src.features.bovw_features as bovw

    descriptors = np.zeros((6, 128), dtype=np.float32)
    monkeypatch.setattr(
        bovw,
        "sift_descriptors",
        lambda image, max_descriptors_per_image=None: descriptors,
    )
    histogram = bovw.compute_bovw_histogram(
        np.zeros((8, 8, 3), dtype=np.uint8),
        _FakeKMeans(),
    )
    assert np.isclose(histogram.sum(), 1.0)
    assert np.all(histogram >= 0)


def test_bovw_features_fit_on_train_and_cache_aligned_splits(tmp_path, monkeypatch):
    import src.features.bovw_features as bovw

    class FakeVocabulary:
        n_clusters = 3
        cluster_centers_ = np.zeros((3, 128), dtype=np.float32)

        def predict(self, descriptors):
            return np.zeros(len(descriptors), dtype=np.int64)

    train_images = [
        np.ones((4, 4, 3), dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.uint8),
    ]
    monkeypatch.setattr(
        bovw,
        "_extract_descriptor_sets",
        lambda images, max_descriptors_per_image=None: [
            np.ones((4, 128), dtype=np.float32)
            if image[0, 0, 0]
            else np.empty((0, 128), dtype=np.float32)
            for image in images
        ],
    )
    fit_inputs = []
    monkeypatch.setattr(
        bovw,
        "_fit_kmeans_vocabulary",
        lambda descriptors, vocabulary_size, seed, max_iter: (
            fit_inputs.append(descriptors.copy()) or FakeVocabulary()
        ),
    )
    monkeypatch.setattr(
        bovw,
        "compute_bovw_histogram",
        lambda image, model: (
            np.array([0.5, 0.25, 0.25], dtype=np.float32)
            if image[0, 0, 0]
            else np.zeros(3, dtype=np.float32)
        ),
    )

    images = {
        "TRAIN": train_images,
        "VAL": [np.ones((4, 4, 3), dtype=np.uint8)],
        "TEST": [np.zeros((4, 4, 3), dtype=np.uint8)],
    }
    image_ids = {
        "TRAIN": ["train-id", "empty-train-id"],
        "VAL": ["val-id"],
        "TEST": ["empty-test-id"],
    }
    labels = {"TRAIN": [0, 1], "VAL": [1], "TEST": [0]}
    metadata = bovw.extract_bovw_features(
        images, image_ids, labels, tmp_path, vocabulary_size=3
    )

    assert len(fit_inputs) == 1
    assert np.all(fit_inputs[0] == 1)
    train_histograms = np.load(tmp_path / "train_histograms.npy")
    assert train_histograms.shape == (2, 3)
    assert np.array_equal(train_histograms[1], np.zeros(3))
    assert np.load(tmp_path / "val_image_ids.npy").tolist() == ["val-id"]
    assert np.array_equal(
        np.load(tmp_path / "test_histograms.npy"), np.zeros((1, 3))
    )
    with np.load(tmp_path / "train_sift_descriptors.npz") as cached:
        assert cached["split"].item() == "TRAIN"
        assert cached["descriptor_image_ids"].tolist() == ["train-id"] * 4
        assert cached["descriptors_per_image"].tolist() == [4, 0]
    assert metadata["fitted_on"] == "TRAIN"
    assert metadata["descriptor_provenance_split"] == "TRAIN"
    assert set(metadata["split_timings"]) == {"TRAIN", "VAL", "TEST"}


def test_bovw_vocabulary_size_is_selected_by_validation_score(
    tmp_path, monkeypatch
):
    import src.features.bovw_features as bovw

    class FakeVocabulary:
        def __init__(self, size):
            self.n_clusters = size

        def predict(self, descriptors):
            return np.arange(len(descriptors), dtype=np.int64) % self.n_clusters

    monkeypatch.setattr(
        bovw,
        "_extract_descriptor_sets",
        lambda images, max_descriptors_per_image=None: [
            np.full((2, 128), image[0, 0, 0], dtype=np.float32)
            for image in images
        ],
    )
    fitted = []
    monkeypatch.setattr(
        bovw,
        "_fit_kmeans_vocabulary",
        lambda descriptors, size, seed, max_iter: (
            fitted.append((descriptors.copy(), size)) or FakeVocabulary(size)
        ),
    )

    def scorer(train_histograms, train_labels, val_histograms, val_labels):
        assert train_histograms.shape[0] == len(train_labels)
        assert val_histograms.shape[0] == len(val_labels)
        return 0.9 if val_histograms.shape[1] == 3 else 0.7

    train = [np.ones((4, 4, 3), dtype=np.uint8)]
    val = [np.full((4, 4, 3), 2, dtype=np.uint8)]
    result = bovw.select_bovw_vocabulary_size(
        train,
        [0],
        val,
        [0],
        scorer,
        vocabulary_sizes=np.array([2, 3]),
        results_path=tmp_path / "selection.json",
    )

    assert [size for descriptors, size in fitted] == [2, 3]
    assert all(np.all(descriptors == 1) for descriptors, _ in fitted)
    assert result["selected_vocabulary_size"] == 3
    assert len(result["validation_scores"]) == 2
    assert (tmp_path / "selection.json").is_file()
    with pytest.raises(ValueError, match="positive integers"):
        bovw.select_bovw_vocabulary_size(
            train, [0], val, [0], scorer, vocabulary_sizes=(2.5,)
        )


def test_path_based_bovw_selection_and_extraction(tmp_path, monkeypatch):
    import cv2
    import src.features.bovw_features as bovw
    from PIL import Image

    class FakeVocabulary:
        def __init__(self, size):
            self.n_clusters = size
            self.cluster_centers_ = np.zeros((size, 128), dtype=np.float32)

        def predict(self, descriptors):
            return np.zeros(len(descriptors), dtype=np.int64)

    def save_pattern(name, blank=False):
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        if not blank:
            for y in range(20, 120, 25):
                for x in range(20, 120, 25):
                    cv2.circle(image, (x, y), 8, (255, 255, 255), -1)
        path = tmp_path / f"{name}.png"
        Image.fromarray(image).save(path)
        return path

    train_paths = [save_pattern("train-a"), save_pattern("train-b")]
    val_paths = [save_pattern("val")]
    test_paths = [save_pattern("test-empty", blank=True)]
    monkeypatch.setattr(
        bovw,
        "_fit_kmeans_vocabulary",
        lambda descriptors, size, seed, max_iter: FakeVocabulary(size),
    )
    full_descriptor_calls = []
    original_sift_descriptors = bovw.sift_descriptors

    def count_full_descriptor_extraction(
        image, max_descriptors_per_image=200, sift=None
    ):
        if max_descriptors_per_image == 10**9:
            full_descriptor_calls.append(image)
        return original_sift_descriptors(
            image, max_descriptors_per_image, sift=sift
        )

    monkeypatch.setattr(
        bovw, "sift_descriptors", count_full_descriptor_extraction
    )

    def scorer(train_x, train_y, val_x, val_y):
        assert train_x.shape[0] == len(train_y)
        assert val_x.shape[0] == len(val_y)
        return 0.9 if val_x.shape[1] == 3 else 0.8

    result = bovw.select_bovw_vocabulary_size_from_paths(
        train_paths,
        [0, 1],
        val_paths,
        [0],
        scorer,
        vocabulary_sizes=(2, 3),
        results_path=tmp_path / "tables" / "scores.json",
        results_csv_path=tmp_path / "tables" / "scores.csv",
    )
    assert result["selected_vocabulary_size"] == 3
    assert len(full_descriptor_calls) == len(train_paths) + len(val_paths)

    image_paths = {
        "TRAIN": train_paths,
        "VAL": val_paths,
        "TEST": test_paths,
    }
    image_ids = {
        "TRAIN": ["train-a", "train-b"],
        "VAL": ["val"],
        "TEST": ["test-empty"],
    }
    labels = {"TRAIN": [0, 1], "VAL": [0], "TEST": [1]}
    metadata = bovw.extract_bovw_features_from_paths(
        image_paths,
        image_ids,
        labels,
        tmp_path / "features",
        vocabulary_size=result["selected_vocabulary_size"],
    )

    assert metadata["fitted_on"] == "TRAIN"
    assert np.load(tmp_path / "features" / "val_histograms.npy").shape == (1, 3)
    assert np.array_equal(
        np.load(tmp_path / "features" / "test_histograms.npy"),
        np.zeros((1, 3), dtype=np.float32),
    )
    assert np.load(tmp_path / "features" / "train_image_ids.npy").tolist() == [
        "train-a",
        "train-b",
    ]
    with np.load(tmp_path / "features" / "train_sift_descriptors.npz") as cache:
        assert cache["descriptor_image_ids"].tolist() == [
            "train-a"
        ] * int(cache["descriptors_per_image"][0]) + [
            "train-b"
        ] * int(cache["descriptors_per_image"][1])


def test_transformer_extraction_reuses_backbone(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from PIL import Image
    import src.features.transformer_features as transformer

    class TinyBackbone(torch.nn.Module):
        def forward(self, batch):
            means = batch.mean(dim=(1, 2, 3), keepdim=True)
            return means.reshape(len(batch), 1).expand(-1, 768)

    def transform(image):
        value = image.getpixel((0, 0))[0] / 255.0
        return torch.full((3, 224, 224), value)

    backbone = (TinyBackbone(), transform, torch.device("cpu"))
    monkeypatch.setattr(
        transformer,
        "build_transformer_backbone",
        lambda device=None: pytest.fail("prebuilt backbone should be reused"),
    )

    image_path = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), color=(128, 64, 32)).save(image_path)
    for split in ("train", "val"):
        metadata = transformer.extract_transformer_features(
            image_paths=[image_path],
            image_ids=[f"{split}-id"],
            labels=[0],
            split=split,
            cache_dir=tmp_path / "cache",
            batch_size=1,
            backbone=backbone,
        )
        features = np.load(tmp_path / "cache" / f"{split}_features.npy")
        ids = np.load(
            tmp_path / "cache" / f"{split}_image_ids.npy",
            allow_pickle=False,
        )
        assert features.shape == (1, 768)
        assert np.all(np.isfinite(features))
        assert ids.tolist() == [f"{split}-id"]
        assert metadata["backbone_reused"] is True


def test_sift_descriptors_and_real_vocabulary():
    import cv2
    from src.features.bovw_features import (
        compute_bovw_histogram,
        fit_bovw_vocabulary,
        sift_descriptors,
    )

    image = np.zeros((192, 192, 3), dtype=np.uint8)
    for y in range(24, 180, 32):
        for x in range(24, 180, 32):
            cv2.circle(image, (x, y), 9, (255, 255, 255), -1)
    descriptors = sift_descriptors(image, max_descriptors_per_image=20)
    assert 0 < len(descriptors) <= 20
    assert descriptors.shape[1] == 128

    vocabulary, train_descriptors = fit_bovw_vocabulary(
        [image, image.copy()],
        vocabulary_size=2,
        seed=42,
        max_descriptors_per_image=20,
    )
    histogram = compute_bovw_histogram(image, vocabulary)
    assert len(train_descriptors) <= 40
    assert histogram.shape == (2,)
    assert np.isclose(histogram.sum(), 1.0)


def test_sift_keypoint_visualization_returns_rgb_image():
    import cv2
    from src.features.bovw_features import visualize_sift_keypoints

    image = np.zeros((128, 128, 3), dtype=np.uint8)
    for y in range(20, 120, 25):
        for x in range(20, 120, 25):
            cv2.circle(image, (x, y), 8, (255, 255, 255), -1)
    result = visualize_sift_keypoints(image)
    assert result.shape == (224, 224, 3)
    assert result.dtype == np.uint8


def test_transformer_feature_is_a_finite_vector():
    torch = pytest.importorskip("torch")
    from src.features.transformer_features import extract_image_feature

    vector = extract_image_feature(
        torch.nn.Identity(),
        lambda image: torch.ones(768),
        np.zeros((8, 8, 3), dtype=np.uint8),
        "cpu",
    )
    assert vector.shape == (768,)
    assert np.all(np.isfinite(vector))


def test_transformer_backbone_is_frozen_and_deterministic(monkeypatch):
    torch = pytest.importorskip("torch")
    weights_module = pytest.importorskip("torchvision.models")
    import src.features.transformer_features as transformer

    class TinyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(3, 768)
            self.heads = torch.nn.Linear(768, 1000)

        def forward(self, image):
            features = self.encoder(image.mean(dim=(2, 3)))
            return self.heads(features)

    def fake_vit_b_16(weights):
        assert weights == weights_module.ViT_B_16_Weights.IMAGENET1K_V1
        return TinyBackbone()

    monkeypatch.setattr(transformer, "vit_b_16", fake_vit_b_16)
    model, transform, device = transformer.build_transformer_backbone("cpu")

    image = np.random.default_rng(42).integers(
        0, 256, size=(240, 240, 3), dtype=np.uint8
    )
    first = transformer.extract_image_feature(model, transform, image, device)
    second = transformer.extract_image_feature(model, transform, image, device)

    assert model.training is False
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert first.shape == (768,)
    assert np.all(np.isfinite(first))
    assert np.array_equal(first, second)
