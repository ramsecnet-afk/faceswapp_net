import pytest


def test_reject_duplicate_or_invalid_duration() -> None:
    from unseen import check_clip

    for frames, fps, same in [(450, 30, True), (449, 30, False), (901, 30, False), (450, 0, False)]:
        with pytest.raises(ValueError):
            check_clip(frames, fps, same)
    check_clip(450, 30, False)
    check_clip(900, 30, False)


def test_incomplete_coverage_cannot_pass() -> None:
    from unseen import verdict

    assert not verdict(100, 30, 0.8)
    assert not verdict(100, 100, 0.2)
    assert verdict(100, 96, 0.21)
