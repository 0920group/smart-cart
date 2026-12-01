"""取出提示被靜默擋下時印 log。

只加 log、不改判斷：每個「購物車裡有這件、卻沒有提示」的分支都要印一行
`[removal-skip] [<tid>] ...`，讓實機沒提示時事後查得到是哪一條、為什麼。
正常提示、籃內撥動、短暫被擋住都不印，擠的時候才不會洗版。
"""

import test_placement_fsm as pf
from test_removal_prompt import (FLOOR_A, OUT, GRACE, grabbed_and_gone, hand_on,
                                 placed, product_map, prompts, take_out)  # noqa: F401

TAG = "[removal-skip]"


def skip_lines(capsys):
    return [ln for ln in capsys.readouterr().out.splitlines() if TAG in ln]


def test_left_without_contact_is_logged(monkeypatch, capsys):
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    capsys.readouterr()
    pf.run(p, 3, [(1, "milk", OUT)])
    assert prompts(p) == []
    [line] = skip_lines(capsys)
    assert "[1]" in line and "milk" in line and "離開籃框" in line
    assert f"上限 {pf.PARAMS.removal_contact_frames}" in line


def test_vanished_without_contact_is_logged_once(monkeypatch, capsys):
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    capsys.readouterr()
    pf.run(p, GRACE + 60, [])
    assert prompts(p) == []
    [line] = skip_lines(capsys)
    assert "[1]" in line and "milk" in line and "消失" in line and "沒碰到" in line


def test_left_then_vanished_outside_is_logged(monkeypatch, capsys):
    """情境：沒碰手就離開籃框（放籃旁）→ 之後在籃外被拿走。兩段都要留紀錄。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    capsys.readouterr()
    pf.run(p, 20, [(1, "milk", OUT)], [hand_on(OUT)])   # 籃外的手不算接觸
    pf.run(p, GRACE + 10, [])
    assert prompts(p) == []
    lines = skip_lines(capsys)
    assert len(lines) == 2
    assert "離開籃框" in lines[0]
    assert "消失" in lines[1] and "OUTSIDE" in lines[1]


def test_normal_take_out_is_not_logged(monkeypatch, capsys):
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    capsys.readouterr()
    take_out(p)
    pf.run(p, GRACE + 10, [])
    assert len(prompts(p)) == 1
    assert skip_lines(capsys) == []


def test_vanished_after_contact_prompt_is_not_logged(monkeypatch, capsys):
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    capsys.readouterr()
    grabbed_and_gone(p)
    pf.run(p, GRACE + 2, [])
    assert len(prompts(p)) == 1
    assert skip_lines(capsys) == []


def test_brief_flicker_is_not_logged(monkeypatch, capsys):
    """擠的時候偵測一閃一閃：沒超過 grace 就回來，不印。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    capsys.readouterr()
    for _ in range(5):
        pf.run(p, GRACE - 5, [])
        pf.run(p, 3, [(1, "milk", FLOOR_A)])
    assert prompts(p) == []
    assert skip_lines(capsys) == []


def test_not_added_item_is_not_logged(monkeypatch, capsys):
    """沒加入購物車的東西拿出去，本來就不用問。"""
    p = pf.make_pipeline(monkeypatch)
    pf.bring_in(p, 1, "milk", FLOOR_A, held=40)
    take_out(p)
    pf.run(p, GRACE + 10, [])
    assert skip_lines(capsys) == []


def test_logging_does_not_change_control_events(monkeypatch):
    """只加 log：控制事件和沒加之前一樣（left_without_contact 一次、沒有提示）。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    pf.run(p, 3, [(1, "milk", OUT)])
    pf.run(p, GRACE + 10, [])
    assert p.control_events["left_without_contact"] == 1
    assert p.control_events["removal"] == 0
    assert p.control_events["removal_vanished"] == 0
