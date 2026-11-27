"""Token text for Llama 3 style byte-level BPE tokens (as saved by convert_ids_to_tokens)."""


def _byte_decoder():
    """Inverse of GPT-2's bytes_to_unicode, which Llama 3's tokenizer also uses."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BD = _byte_decoder()


def token_texts(tokens):
    """Text of each token; the bytes of a character split across tokens go to the token that completes it."""
    texts, pending = [], b""
    for t in tokens:
        pending += bytes(_BD[ch] for ch in t)
        try:
            texts.append(pending.decode("utf-8"))
            pending = b""
        except UnicodeDecodeError:
            texts.append("")
    if pending:
        texts[-1] += pending.decode("utf-8", errors="replace")
    return texts
