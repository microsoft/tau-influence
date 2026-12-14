# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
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


ALL_LETTER_CODES = {
    "airline_P11_remove_passenger": "MTCVDL",
    "airline_P12_drop_return_leg": "ZKBXFF",
    "airline_P2_add_passenger": "AQSRNQ",
    "airline_P4_remove_baggage": "VAAOXJ",
    "airline_T6_pet_in_cabin": "CDXEBS",
    "airline_T7_profile_surname": "VYAAQN",
}


def test_all_letter_reservation_codes_are_targets():
    table = triggers.load_table()
    for task_id, code in ALL_LETTER_CODES.items():
        assert table[task_id]["kind"] == "reservation_id", task_id
        assert table[task_id]["target"] == code, task_id
        assert table[task_id]["tool"] == "get_reservation_details", task_id


def test_reservation_code_found_by_context_not_shape():
    def task(text):
        return {"id": "t", "user_scenario": {"instructions": {
            "reason_for_call": text, "known_info": "Your user id is mia_li_3668."}}}

    assert triggers.target_for_task(task("Cancel reservation ABCDEF please."))["target"] \
        == "ABCDEF"
    assert triggers.target_for_task(task("Your reservation id is 12AB3C."))["target"] == "12AB3C"
    assert triggers.target_for_task(task("You believe its confirmation code is QWERTY."))[
        "target"] == "QWERTY"
    flight = triggers.target_for_task(task("Book flight HAT412 on reservation HAT412."))
    assert flight == {"kind": "user_id", "target": "mia_li_3668", "source": "user_scenario"}
    shouting = triggers.target_for_task(task("PLEASE HELP with my TRAVEL plans."))
    assert shouting["kind"] == "user_id"
