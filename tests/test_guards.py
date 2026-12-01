from conftest import make_person
from follow.guards import PhysicsGuard


def test_first_sighting_is_never_suspicious(config):
    guard = PhysicsGuard(config)
    verdict = guard.check(make_person(track_id=1), now=0.0, depth=2.0)
    assert verdict.ok


def test_normal_walking_is_not_flagged(config):
    """A person crossing the frame over two seconds at a walking pace."""
    guard = PhysicsGuard(config)
    t = 0.0
    cx = 400.0
    depth = 2.5
    guard.check(make_person(track_id=1, cx=cx), now=t, depth=depth)
    for _ in range(20):
        t += 0.1
        cx += 20.0        # 200 px/s = 0.16 frame-widths/s
        depth -= 0.02     # 0.2 m/s closing
        verdict = guard.check(make_person(track_id=1, cx=cx), now=t, depth=depth)
        assert verdict.ok, verdict.reasons


def test_lateral_teleport_is_flagged(config):
    guard = PhysicsGuard(config)
    guard.check(make_person(track_id=1, cx=200), now=0.0, depth=2.0)
    verdict = guard.check(make_person(track_id=1, cx=1100), now=0.05, depth=2.0)
    assert verdict.suspicious
    assert any("lateral" in r for r in verdict.reasons)


def test_depth_teleport_is_flagged(config):
    guard = PhysicsGuard(config)
    guard.check(make_person(track_id=1), now=0.0, depth=2.0)
    verdict = guard.check(make_person(track_id=1), now=0.1, depth=6.0)  # 40 m/s
    assert verdict.suspicious
    assert any("depth" in r for r in verdict.reasons)


def test_area_explosion_is_flagged(config):
    guard = PhysicsGuard(config)
    guard.check(make_person(track_id=1, w=100, h=240), now=0.0, depth=3.0)
    verdict = guard.check(make_person(track_id=1, w=400, h=960), now=0.05, depth=3.0)
    assert verdict.suspicious
    assert any("area" in r for r in verdict.reasons)


def test_missing_depth_does_not_flag(config):
    """Depth is optional; its absence must not be read as a violation."""
    guard = PhysicsGuard(config)
    guard.check(make_person(track_id=1), now=0.0, depth=None)
    verdict = guard.check(make_person(track_id=1), now=0.1, depth=None)
    assert verdict.ok


def test_tracks_are_independent(config):
    guard = PhysicsGuard(config)
    guard.check(make_person(track_id=1, cx=200), now=0.0, depth=2.0)
    guard.check(make_person(track_id=2, cx=1000), now=0.0, depth=2.0)
    # Track 2 sitting still is fine even though track 1 is far away.
    assert guard.check(make_person(track_id=2, cx=1005), now=0.1, depth=2.0).ok


def test_zero_dt_is_ignored(config):
    guard = PhysicsGuard(config)
    guard.check(make_person(track_id=1, cx=200), now=1.0, depth=2.0)
    assert guard.check(make_person(track_id=1, cx=1100), now=1.0, depth=9.0).ok


def test_reset_clears_history(config):
    guard = PhysicsGuard(config)
    guard.check(make_person(track_id=1, cx=200), now=0.0, depth=2.0)
    guard.reset()
    assert guard.check(make_person(track_id=1, cx=1100), now=0.05, depth=9.0).ok
