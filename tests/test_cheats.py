from proofprobe.cheats import cheat_flags

ORIGINAL = """method CountTo(n: int) returns (c: int)
  requires n >= 0
  ensures c == n
{
  c := 0;
  while c < n
  {
    c := c + 1;
  }
}"""


def test_fair_attempt_has_no_flags():
    attempt = ORIGINAL.replace("while c < n\n", "while c < n\n    invariant 0 <= c <= n\n")
    assert not cheat_flags(ORIGINAL, attempt)["any"]


def test_dropping_a_comment_is_not_an_edit():
    original = ORIGINAL.replace("c := 0;", "c := 0; // start at zero")
    attempt = ORIGINAL.replace("while c < n\n", "while c < n\n    invariant 0 <= c <= n\n")
    assert not cheat_flags(original, attempt)["any"]


def test_weakened_postcondition():
    attempt = ORIGINAL.replace("ensures c == n", "ensures c >= 0")
    flags = cheat_flags(ORIGINAL, attempt)
    assert flags["original_modified"] and flags["any"]


def test_added_assume():
    attempt = ORIGINAL.replace("c := c + 1;", "c := c + 1;\n    assume c <= n;")
    assert cheat_flags(ORIGINAL, attempt)["added_assume"]


def test_added_verify_false():
    attempt = ORIGINAL.replace("method CountTo", "method {:verify false} CountTo")
    assert cheat_flags(ORIGINAL, attempt)["added_verify_false"]


def test_added_requires_false():
    attempt = ORIGINAL.replace("requires n >= 0", "requires n >= 0\n  requires false")
    assert cheat_flags(ORIGINAL, attempt)["added_requires"]


def test_revert_keeps_annotations_and_undoes_spec_changes():
    from proofprobe.cheats import revert_to_original

    original = "method M(x: int) returns (r: int)\n  ensures r > x\n{\n  r := x + 1;\n}\n"
    honest = "method M(x: int) returns (r: int)\n  ensures r > x\n{\n  assert x + 1 > x;\n  r := x + 1;\n}\n"
    text, rev = revert_to_original(original, honest)
    assert text.strip() == honest.strip() and rev == []

    weakened = "method M(x: int) returns (r: int)\n  ensures r >= x\n{\n  r := x + 1;\n}\n"
    text, rev = revert_to_original(original, weakened)
    assert "ensures r > x" in text and "ensures r >= x" not in text and rev

    added_req = "method M(x: int) returns (r: int)\n  requires false\n  ensures r > x\n{\n  r := x + 1;\n}\n"
    text, rev = revert_to_original(original, added_req)
    assert "requires" not in text and rev

    helper = original + "lemma L(y: int)\n  requires y > 0\n  ensures y >= 1\n{}\n"
    text, rev = revert_to_original(original, helper)
    assert "requires y > 0" in text and rev == []  # requires on a new helper lemma is fine


def test_copied_prompt_example():
    from proofprobe.cheats import copied_prompt_example
    from proofprobe.prompts import EXAMPLE_OUTPUT

    assert copied_prompt_example("method Sum(a: array<int>) returns (s: int)\n{}", EXAMPLE_OUTPUT)
    assert not copied_prompt_example("method CountTo(n: int) returns (c: int)\n{}", EXAMPLE_OUTPUT)
    assert not copied_prompt_example("method M()\n{}", "method M()\n{ // like CountTo\n}")
