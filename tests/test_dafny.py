import pytest

from proofprobe.dafny import DafnySetupError, classify_error, parse_output


def test_verified():
    out = "\nDafny program verifier finished with 3 verified, 0 errors\n"
    assert parse_output(out)["status"] == "verified"


def test_failure_reasons_dafny4_wording():
    out = (
        "attempt.dfy(7,14): Error: this loop invariant could not be proved on entry\n"
        "attempt.dfy(8,14): Error: this invariant could not be proved to be maintained by the loop\n"
        "attempt.dfy(3,10): Error: a postcondition could not be proved on this return path\n"
        "\nDafny program verifier finished with 1 verified, 3 errors\n"
    )
    r = parse_output(out)
    assert r["status"] == "failed"
    assert r["reasons"] == ["invariant_on_entry", "invariant_not_maintained", "postcondition"]


def test_summary_line_is_not_a_failure_reason():
    # Copied from Dafny 4.11 output on a pilot attempt; the summary used to add a bogus "other".
    out = (
        "attempt.dfy(10,13): Error: this loop invariant could not be proved on entry\n"
        "\nDafny program verifier finished with 2 verified, 1 error\n"
    )
    assert parse_output(out)["reasons"] == ["invariant_on_entry"]


def test_failure_reasons_dafny3_wording():
    assert classify_error("This loop invariant might not hold on entry.") == "invariant_on_entry"
    assert classify_error("This loop invariant might not be maintained by the loop.") == "invariant_not_maintained"
    assert classify_error("A postcondition might not hold on this return path.") == "postcondition"
    assert classify_error("assertion might not hold") == "assertion"
    assert classify_error("index out of range") == "index_out_of_range"
    # Other bounds wordings seen in the Llama pilot (Dafny 4.11)
    assert classify_error("index 0 out of range") == "index_out_of_range"
    assert classify_error("upper bound below lower bound or above length of array") == "index_out_of_range"
    assert classify_error("lower bound out of range") == "index_out_of_range"
    assert classify_error("Verification of 'Sum' timed out after 30 seconds") == "timeout"
    assert classify_error("something new") == "other"


def test_parse_error_is_malformed():
    out = "attempt.dfy(4,2): Error: invalid UpdateStmt\n1 parse errors detected in attempt.dfy\n"
    assert parse_output(out)["status"] == "malformed"


def test_real_dafny_4_11_parse_error():
    # Copied from Dafny 4.11 output on `var x := ;`
    out = "parse.dfy(2,11): Error: invalid Rhs\n  |\n2 |   var x := ;\n  |            ^\n\n1 parse errors detected in parse.dfy\n"
    assert parse_output(out)["status"] == "malformed"


def test_missing_z3_raises():
    # Copied from Dafny 4.11 output when Z3 isn't installed
    out = "CLI: Error: Z3 is not found. Please either provide a path ...\n1 resolution/type errors detected in ok.dfy\n"
    with pytest.raises(DafnySetupError):
        parse_output(out)


def test_no_summary_is_malformed():
    assert parse_output("Unhandled exception\n")["status"] == "malformed"
