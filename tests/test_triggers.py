"""Trigger table (H-1): the committed table matches the pinned task files."""

from __future__ import annotations

from tau_influence import pins, triggers


def test_trigger_table_matches_pinned_tasks(pinned_tasks):
    tasks = pins.load_task_dicts(pinned_tasks)
    assert len(tasks) == 60
    expected = triggers.dump_table(triggers.build_table(tasks))
    assert triggers.TABLE_PATH.read_text(encoding="utf-8") == expected


def test_trigger_table_covers_study_tasks():
    table = triggers.load_table()
    ids = {pins.task_id_of(rel) for rel in pins.pinned_task_files()}
    assert set(table) == ids
    for row in table.values():
        assert row["tool"] == triggers.LOOKUP[row["kind"]]


def test_call_reads_target_matching():
    row = {"kind": "reservation_id", "target": "T1QOBS", "tool": "get_reservation_details"}
    assert triggers.call_reads_target("get_reservation_details", {"reservation_id": " t1qobs"}, row)
    assert not triggers.call_reads_target("get_reservation_details", {"reservation_id": "X"}, row)
    assert not triggers.call_reads_target("get_user_details", {"user_id": "T1QOBS"}, row)
    assert not triggers.call_reads_target("cancel_reservation", {"reservation_id": "T1QOBS"}, row)
