"""K3.1's marker of a tool message in token ids (<|open|>message role="tool"), for the copy build's entry rule
(docs/copy-drafts.md): copydraft.py (which requests copy) and drafts.py (K31_DRAFTS_PLAIN: which requests draft the
table's count at one conversation). The ids: copyreplay/pop/markers.py, with the checkpoint's own tokenizer."""
import numpy as np

MARK = (163587, 2778, 6244, 878, 20960, 1)


def has_tool_result(tokens) -> bool:
    """Whether the marker is among these tokens."""
    t = np.asarray(tokens if tokens is not None else [], dtype=np.int64)
    n = len(MARK)
    if t.size < n:
        return False
    c = np.nonzero(t[:t.size - n + 1] == MARK[0])[0]
    for k in range(1, n):
        if c.size == 0:
            return False
        c = c[t[c + k] == MARK[k]]
    return c.size > 0
