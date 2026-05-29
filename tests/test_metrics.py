from emotion_bind.metrics import compute_metrics


def test_compute_metrics_keys():
    metrics = compute_metrics([0, 1, 1, 2], [0, 1, 0, 2], ["a", "b", "c"])
    assert metrics["accuracy"] == 0.75
    assert "uar" in metrics
    assert "war" in metrics
    assert "weighted_f1" in metrics

