"""Full-loop simulation: appear -> bind -> follow -> vanish -> LOST ->
reacquire -> follow -> vanish -> timeout -> IDLE.
"""

import numpy as np

from follow.config import Config
from follow.pipeline import FollowPipeline, build_demo
from follow.types import State


def run(pipeline, inputs):
    return [pipeline.step(inp) for inp in inputs]


def test_demo_visits_the_scripted_state_sequence():
    config = Config(bind_rule="r0", enroll_phase=False)  # build_demo 用 R0 姿勢綁定、綁定後直接跟隨
    pipeline, inputs = build_demo(config)
    results = run(pipeline, inputs)

    assert len(results) == 200

    # Compress to the order in which states were first entered.
    order = []
    for r in results:
        if not order or order[-1] != r.state:
            order.append(r.state)

    assert order[0] is State.IDLE
    assert State.FOLLOWING in order
    assert State.WAITING in order, "close-approach segment should enter WAITING"
    assert State.LOST in order
    assert order[-1] is State.IDLE, "should time out back to IDLE by the end"

    # The target is reacquired: FOLLOWING appears again after the first LOST.
    first_lost = order.index(State.LOST)
    assert State.FOLLOWING in order[first_lost:], "never reacquired after LOST"


def test_watchdog_step_emits_zero_command():
    config = Config(bind_rule="r0", enroll_phase=False)  # build_demo 用 R0 姿勢綁定、綁定後直接跟隨
    pipeline, inputs = build_demo(config)
    results = run(pipeline, inputs)

    tripped = [r for r in results if r.watchdog_tripped]
    assert tripped, "demo should exercise the watchdog"
    for r in tripped:
        assert r.command.is_zero(), "watchdog must force a zero command"


def test_no_motion_while_idle_or_lost():
    config = Config(bind_rule="r0", enroll_phase=False)  # build_demo 用 R0 姿勢綁定、綁定後直接跟隨
    pipeline, inputs = build_demo(config)
    for result in run(pipeline, inputs):
        if result.state in (State.IDLE, State.LOST):
            assert result.command.linear_x == 0.0, f"{result.state} commanded forward motion"


def test_no_linear_motion_while_waiting():
    config = Config(bind_rule="r0", enroll_phase=False)  # build_demo 用 R0 姿勢綁定、綁定後直接跟隨
    pipeline, inputs = build_demo(config)
    waiting = [r for r in run(pipeline, inputs) if r.state is State.WAITING]
    assert waiting, "demo should exercise WAITING"
    for r in waiting:
        assert r.command.linear_x == 0.0


def test_commands_stay_within_limits_across_the_run():
    config = Config(bind_rule="r0", enroll_phase=False)  # build_demo 用 R0 姿勢綁定、綁定後直接跟隨
    pipeline, inputs = build_demo(config)
    for result in run(pipeline, inputs):
        assert abs(result.command.linear_x) <= config.max_linear_ms + 1e-9
        assert abs(result.command.angular_z) <= config.max_angular_rads + 1e-9


def test_target_id_is_none_once_back_in_idle():
    config = Config(bind_rule="r0", enroll_phase=False)  # build_demo 用 R0 姿勢綁定、綁定後直接跟隨
    pipeline, inputs = build_demo(config)
    results = run(pipeline, inputs)
    assert results[-1].state is State.IDLE
    assert results[-1].target_id is None


def test_pipeline_without_scorer_still_runs():
    """No ReID configured: binding works, verification simply never fires."""
    config = Config(bind_rule="r0", enroll_phase=False)  # build_demo 用 R0 姿勢綁定、綁定後直接跟隨
    _, inputs = build_demo(config)
    pipeline = FollowPipeline(config=config, scorer=None)
    results = [pipeline.step(inp) for inp in inputs]
    assert any(r.state is State.FOLLOWING for r in results)
