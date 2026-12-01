"""綁定成功／建檔完成的終端機提示：只寫 stdout，不影響決策。"""
import sys
from types import SimpleNamespace as NS

import pytest

from follow import runner
from follow.diagnostics import TransitionReason
from follow.types import State


def _t(reason, to_state):
    return NS(reason=reason, to_state=to_state)


def test_bind_success_asks_operator_to_turn_around():
    line = runner.operator_notice(_t(TransitionReason.BIND_SUCCESS, State.ENROLLING.value), 9)
    assert line == "==== 已綁定 track 9，請原地慢慢轉一圈 ====" and "\n" not in line


def test_bind_success_without_enroll_phase_does_not_ask_to_turn():
    line = runner.operator_notice(_t(TransitionReason.BIND_SUCCESS, State.FOLLOWING.value), 3)
    assert "轉一圈" not in line and "track 3" in line


def test_enroll_done():
    assert runner.operator_notice(_t(TransitionReason.ENROLL_DONE, State.FOLLOWING.value), 9) == \
        "==== 建檔完成，可以開始走 ===="


@pytest.mark.parametrize("reason", [r for r in TransitionReason
                                    if r not in (TransitionReason.BIND_SUCCESS, TransitionReason.ENROLL_DONE)])
def test_other_transitions_are_silent(reason):
    assert runner.operator_notice(_t(reason, State.LOST.value), 1) is None


def test_no_transition_is_silent(capsys):
    runner.print_operator_notice(NS(transition=None), 1)
    runner.print_operator_notice(NS(), 1)
    assert capsys.readouterr().out == ""


def test_prints_to_stdout_only(capsys):
    runner.print_operator_notice(NS(transition=_t(TransitionReason.ENROLL_DONE, State.FOLLOWING.value)), 1)
    cap = capsys.readouterr()
    assert cap.out.strip() == "==== 建檔完成，可以開始走 ====" and cap.err == ""


def test_broken_stdout_never_raises(monkeypatch):
    class Broken:
        def write(self, *_):
            raise BrokenPipeError

        def flush(self):
            raise BrokenPipeError

    monkeypatch.setattr(sys, "stdout", Broken())
    runner.print_operator_notice(NS(transition=_t(TransitionReason.ENROLL_DONE, State.FOLLOWING.value)), 1)
