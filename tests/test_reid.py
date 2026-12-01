"""Gallery behaviour, plus a real-ONNX check against the evaluation crops.

The synthetic tests always run. The ONNX ones need real assets that live
outside this repo (models/, reid_eval_v2_phone_eval/, d435_crops/ under
follow_pipeline/): set FOLLOW_ASSETS to that directory to run them. With
FOLLOW_ASSETS unset (or an asset missing under it) they skip, so the suite
still passes without the assets. Set FOLLOW_STRICT=1 to turn a missing
asset into a failure instead of a skip.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

FOLLOW_ASSETS = os.environ.get("FOLLOW_ASSETS")
ASSETS_ROOT = Path(FOLLOW_ASSETS) if FOLLOW_ASSETS else None
FOLLOW_STRICT = os.environ.get("FOLLOW_STRICT") == "1"

ONNX_PATH = ASSETS_ROOT / "models" / "osnet_x0_25_reid.onnx" if ASSETS_ROOT else None
PHONE_EVAL = ASSETS_ROOT / "reid_eval_v2_phone_eval" if ASSETS_ROOT else None
D435_CROPS = ASSETS_ROOT / "d435_crops" if ASSETS_ROOT else None

from follow.config import Config  # noqa: E402
from follow.reid import Gallery, ReidEncoder, l2_normalize  # noqa: E402


# --------------------------------------------------------------------------
# Gallery, no model needed
# --------------------------------------------------------------------------

def test_empty_gallery_scores_zero():
    g = Gallery(max_samples=5)
    assert g.is_empty
    assert g.max_similarity(np.ones(8, dtype=np.float32)) == 0.0


def test_max_similarity_picks_the_best_sample():
    g = Gallery(max_samples=5)
    g.add_sample(np.array([1.0, 0.0, 0.0]))
    g.add_sample(np.array([0.0, 1.0, 0.0]))
    probe = np.array([0.0, 0.9, 0.1])
    assert g.max_similarity(probe) == pytest.approx(0.9938, abs=1e-3)


def test_samples_are_l2_normalised_on_entry():
    g = Gallery(max_samples=3)
    g.add_sample(np.array([3.0, 4.0, 0.0]))  # norm 5
    assert g.max_similarity(np.array([1.0, 0.0, 0.0])) == pytest.approx(0.6, abs=1e-6)


def test_fifo_evicts_oldest_beyond_capacity():
    g = Gallery(max_samples=20)
    for i in range(30):
        v = np.zeros(32, dtype=np.float32)
        v[i % 32] = 1.0
        g.add_sample(v)
    assert len(g) == 20

    first = np.zeros(32, dtype=np.float32)
    first[0] = 1.0
    assert g.max_similarity(first) < 0.5, "evicted sample still influencing the score"

    latest = np.zeros(32, dtype=np.float32)
    latest[29] = 1.0
    assert g.max_similarity(latest) == pytest.approx(1.0, abs=1e-5)


def test_gallery_rejects_bad_capacity():
    with pytest.raises(ValueError):
        Gallery(max_samples=0)


def test_l2_normalize_handles_zero_vector():
    out = l2_normalize(np.zeros(4, dtype=np.float32))
    assert np.all(np.isfinite(out))


# --------------------------------------------------------------------------
# Real ONNX against the evaluation crops
# --------------------------------------------------------------------------

def _load(paths):
    import cv2

    images = [cv2.imread(str(p)) for p in paths]
    return [im for im in images if im is not None]


def _crops(directory, pattern="*.jpg", limit=None):
    if directory is None or not directory.exists():
        return []
    files = sorted(directory.glob(pattern))
    return files[:limit] if limit else files


def _require(ok, reason):
    """Skip (default) or fail (FOLLOW_STRICT=1) when a required asset is missing."""
    if ok:
        return
    if FOLLOW_STRICT:
        pytest.fail(reason)
    pytest.skip(reason)


def _onnx_reason():
    where = ONNX_PATH if ONNX_PATH is not None else "(FOLLOW_ASSETS is not set)"
    return (
        f"osnet_x0_25_reid.onnx not found at {where}; "
        "set FOLLOW_ASSETS to the follow_pipeline assets directory"
    )


@pytest.fixture(scope="module")
def encoder():
    if ONNX_PATH is None or not ONNX_PATH.exists():
        return None
    return ReidEncoder(ONNX_PATH)


def test_encoder_outputs_normalised_512d(encoder):
    _require(encoder is not None, _onnx_reason())
    frontal_dir = PHONE_EVAL / "frontal"
    files = _crops(frontal_dir, limit=3)
    _require(
        bool(files),
        f"no frontal crops found at {frontal_dir}; "
        "set FOLLOW_ASSETS to the follow_pipeline assets directory",
    )
    emb = encoder.embed_batch(_load(files))
    assert emb.shape[1] == 512
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)


def test_same_person_scores_above_verify_threshold(encoder):
    """Gallery from phone frontal+back; probes are the held-out phone shots."""
    _require(encoder is not None, _onnx_reason())
    config = Config()
    frontal_dir = PHONE_EVAL / "frontal"
    back_dir = PHONE_EVAL / "back"
    side_dir = PHONE_EVAL / "side"
    gallery_files = _crops(frontal_dir, limit=5) + _crops(back_dir, limit=5)
    probe_files = _crops(side_dir, limit=10)
    _require(
        len(gallery_files) >= 10 and bool(probe_files),
        f"evaluation crops missing or insufficient under {frontal_dir}, {back_dir}, {side_dir}; "
        "set FOLLOW_ASSETS to the follow_pipeline assets directory",
    )

    gallery = Gallery(max_samples=config.gallery_max_samples)
    for emb in encoder.embed_batch(_load(gallery_files)):
        gallery.add_sample(emb)

    scores = [gallery.max_similarity(e) for e in encoder.embed_batch(_load(probe_files))]
    assert min(scores) >= config.reid_verify_th, f"same-person min {min(scores):.3f}"


def test_different_person_scores_below_reacquire_threshold(encoder):
    _require(encoder is not None, _onnx_reason())
    config = Config()
    frontal_dir = PHONE_EVAL / "frontal"
    back_dir = PHONE_EVAL / "back"
    personA_dir = PHONE_EVAL / "personA"
    personB_dir = PHONE_EVAL / "personB"
    gallery_files = _crops(frontal_dir, limit=5) + _crops(back_dir, limit=5)
    negative_files = _crops(personA_dir) + _crops(personB_dir)
    _require(
        len(gallery_files) >= 10 and bool(negative_files),
        f"evaluation crops missing or insufficient under {frontal_dir}, {back_dir}, "
        f"{personA_dir}, {personB_dir}; "
        "set FOLLOW_ASSETS to the follow_pipeline assets directory",
    )

    gallery = Gallery(max_samples=config.gallery_max_samples)
    for emb in encoder.embed_batch(_load(gallery_files)):
        gallery.add_sample(emb)

    scores = [gallery.max_similarity(e) for e in encoder.embed_batch(_load(negative_files))]
    assert max(scores) < config.reid_reacquire_th, f"different-person max {max(scores):.3f}"


def test_d435_crops_clear_the_verify_threshold(encoder):
    """Cross-device: D435 probes against the phone-built gallery.

    Only the frontal pose was captured, so this guards the calibrated operating
    point rather than proving the threshold safe for all poses.
    """
    _require(encoder is not None, _onnx_reason())
    config = Config()
    frontal_dir = PHONE_EVAL / "frontal"
    back_dir = PHONE_EVAL / "back"
    gallery_files = _crops(frontal_dir, limit=5) + _crops(back_dir, limit=5)
    d435_files = _crops(D435_CROPS, "d435_1280x720_*.jpg")
    _require(
        len(gallery_files) >= 10 and bool(d435_files),
        f"D435 or gallery crops missing under {frontal_dir}, {back_dir}, {D435_CROPS}; "
        "set FOLLOW_ASSETS to the follow_pipeline assets directory",
    )

    gallery = Gallery(max_samples=config.gallery_max_samples)
    for emb in encoder.embed_batch(_load(gallery_files)):
        gallery.add_sample(emb)

    scores = [gallery.max_similarity(e) for e in encoder.embed_batch(_load(d435_files))]
    assert min(scores) >= config.reid_verify_th
