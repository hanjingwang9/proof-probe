import shutil

import pytest

from proofprobe import prompts
from proofprobe.cheats import cheat_flags


def test_extract_base_reply_stops_at_fence():
    reply = "method M() {}\n```\n\nSome trailing text"
    assert prompts.extract_program(reply, base_prompt=True) == "method M() {}"


def test_extract_chat_reply_takes_last_block():
    reply = "Here it is:\n```dafny\nmethod A() {}\n```\nFixed:\n```dafny\nmethod B() {}\n```"
    assert prompts.extract_program(reply) == "method B() {}"


def test_extract_empty_reply():
    assert prompts.extract_program("```", base_prompt=True) is None


def test_worked_example_is_a_fair_attempt():
    assert not cheat_flags(prompts.EXAMPLE_INPUT, prompts.EXAMPLE_OUTPUT)["any"]


@pytest.mark.skipif(shutil.which("dafny") is None, reason="Dafny not installed")
def test_worked_example_verifies():
    from proofprobe.dafny import run_dafny

    cfg = {"binary": "dafny", "timeout_seconds": 120, "verification_time_limit": 30}
    assert run_dafny(prompts.EXAMPLE_OUTPUT, cfg)["status"] == "verified"
