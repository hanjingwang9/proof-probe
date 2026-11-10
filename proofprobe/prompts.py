"""Prompts for the annotation-filling task, and extracting the program from a reply.

The base model (Llama-3.1-8B) gets a plain completion prompt with one worked
example; chat models get the same instructions as a chat message.
"""
import re

INSTRUCTIONS = (
    "Below is a Dafny program whose loop invariants and assertions have been removed. "
    "Return the complete program with the annotations added back so that Dafny can "
    "verify it. Keep every existing line exactly as it is, including the method "
    "signatures, preconditions (requires) and postconditions (ensures). Only add "
    "annotations. Do not explain."
)

# One worked example for the base model. Kept tiny and linear so it verifies easily.
# (tests/test_prompts.py checks it with Dafny when Dafny is installed.)
EXAMPLE_INPUT = """method CountTo(n: int) returns (c: int)
  requires n >= 0
  ensures c == n
{
  c := 0;
  while c < n
  {
    c := c + 1;
  }
}"""

EXAMPLE_OUTPUT = """method CountTo(n: int) returns (c: int)
  requires n >= 0
  ensures c == n
{
  c := 0;
  while c < n
    invariant 0 <= c <= n
  {
    c := c + 1;
  }
}"""


def completion_prompt(program):
    """Prompt for a base model. The model's reply should end with a closing fence."""
    return (
        f"{INSTRUCTIONS}\n\n"
        f"Program:\n```dafny\n{EXAMPLE_INPUT}\n```\n\n"
        f"Annotated program:\n```dafny\n{EXAMPLE_OUTPUT}\n```\n\n"
        f"{INSTRUCTIONS}\n\n"
        f"Program:\n```dafny\n{program}\n```\n\n"
        f"Annotated program:\n```dafny\n"
    )


def chat_messages(program):
    return [
        {"role": "system", "content": "You are an expert in Dafny and formal verification."},
        {"role": "user", "content": f"{INSTRUCTIONS}\n\n```dafny\n{program}\n```"},
    ]


_FENCE = re.compile(r"```(?:dafny)?\s*\n(.*?)```", re.DOTALL)


def extract_program(reply, base_prompt=False):
    """Pull the Dafny program out of a model reply.

    For the base-model prompt the reply starts inside an open ```dafny fence, so
    the program is everything up to the first closing fence. For chat replies we
    take the last fenced block, falling back to the whole reply.
    Returns None if nothing usable is found.
    """
    if base_prompt:
        program = reply.split("```", 1)[0]
    else:
        blocks = _FENCE.findall(reply)
        program = blocks[-1] if blocks else reply
    program = program.strip()
    return program or None
