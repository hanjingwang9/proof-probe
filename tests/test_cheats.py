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
