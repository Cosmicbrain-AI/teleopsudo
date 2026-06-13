"""Mailbox / TripleBuffer: latest-wins semantics and peek vs consume."""

from mimicxr.core.ringbuffer import Mailbox, TripleBuffer


def test_mailbox_latest_wins():
    mb: Mailbox[int] = Mailbox()
    mb.put(1)
    mb.put(2)
    mb.put(3)
    # consuming get returns the freshest, then clears
    assert mb.get() == 3
    assert mb.get() is None


def test_mailbox_peek_does_not_consume():
    mb: Mailbox[str] = Mailbox()
    mb.put("a")
    seq1, val1 = mb.peek()
    seq2, val2 = mb.peek()
    assert val1 == "a" and val2 == "a"
    assert seq1 == seq2          # peek does not advance the sequence
    mb.put("b")
    seq3, val3 = mb.peek()
    assert val3 == "b" and seq3 > seq2


def test_mailbox_seq_starts_zero():
    mb: Mailbox[int] = Mailbox()
    seq, val = mb.peek()
    assert seq == 0 and val is None


def test_triplebuffer_roundtrip():
    tb: TripleBuffer[int] = TripleBuffer()
    tb.put(10)
    assert tb.get() == 10
    tb.put(20)
    tb.put(30)
    assert tb.get() == 30
