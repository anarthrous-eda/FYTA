"""A large saved result remains a gzip stream with the same two pickles."""
from __future__ import annotations

import gzip
import pickle
import struct
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from fyta import solve_cache as sc


def _packet(tmp_path):
    values = np.random.default_rng(165).normal(size=(187, 89))
    data = {"temperature": values, "other": values[:, ::3], "text": b"\0" * 2057}
    header = {"format": sc._FORMAT, "setup": "trial"}
    body = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
    return sc.Packed(tmp_path / "results.pkl.gz", header, body)


@pytest.mark.parametrize("cpus", [None, 1, 3, 16])
def test_all_blocks_are_one_readable_stream(tmp_path, monkeypatch, cpus):
    monkeypatch.setattr(sc, "_BLOCK", 8191)  # Split inside a NumPy array.
    monkeypatch.setattr(sc.os, "cpu_count", lambda: cpus)
    packet = _packet(tmp_path)
    assert sc.write(packet)
    with gzip.open(packet.path, "rb") as stream:
        header = pickle.load(stream)
        got = pickle.load(stream)
        assert stream.read() == b""
    encoded = pickle.dumps(header, protocol=pickle.HIGHEST_PROTOCOL)
    assert gzip.decompress(packet.path.read_bytes()) == encoded + packet.body
    index = header.pop("gzip_members", None)
    assert header == packet.header
    assert (index is not None) == bool(cpus and cpus > 2)
    with packet.path.open("rb") as f, gzip.GzipFile(fileobj=f, mode="rb") as stream:
        pickle.load(stream)
        actual = sc._read_body(f, stream, index)
    expected = pickle.loads(packet.body)
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key])
        np.testing.assert_array_equal(actual[key], expected[key])


def test_worker_unavailable_continues_on_one_thread(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "_BLOCK", 8191)
    monkeypatch.setattr(sc.os, "cpu_count", lambda: 4)
    packet = _packet(tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("cannot start thread")

    monkeypatch.setattr(ThreadPoolExecutor, "submit", fail)
    assert sc.write(packet)
    with gzip.open(packet.path, "rb") as stream:
        header = pickle.load(stream)
        assert header.pop("gzip_members")
        assert header == packet.header
        assert stream.read() == packet.body


def test_failed_member_does_not_replace_the_previous_result(tmp_path, monkeypatch):
    packet = _packet(tmp_path)
    assert sc.write(packet)
    old = packet.path.read_bytes()
    monkeypatch.setattr(sc, "_BLOCK", 8191)
    monkeypatch.setattr(sc.os, "cpu_count", lambda: 4)
    compress = zlib.compress

    def fail_body(data, *args, **kwargs):
        if isinstance(data, memoryview):
            raise zlib.error("test compression failure")
        return compress(data, *args, **kwargs)

    monkeypatch.setattr(zlib, "compress", fail_body)
    assert not sc.write(packet)
    assert packet.path.read_bytes() == old
    assert list(tmp_path.iterdir()) == [packet.path]


def _saved(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "_BLOCK", 8191)
    monkeypatch.setattr(sc.os, "cpu_count", lambda: 4)
    board = SimpleNamespace(variant=None)
    key = {"schema": sc.SCHEMA, "variant": ""}
    monkeypatch.setattr(sc, "design_key", lambda _: key)
    header = {"format": sc._FORMAT, "design": key}
    mesh = SimpleNamespace(_cache={}, _build_key=None)
    a = SimpleNamespace(model=SimpleNamespace(mesh=mesh), payload=_packet(tmp_path).body)
    path = sc.cache_path(tmp_path, board)
    assert sc.write(sc.Packed(path, header, pickle.dumps(a, protocol=pickle.HIGHEST_PROTOCOL)))
    assert sc.load(tmp_path, board) is not None
    return board, path


def test_saved_solve_needs_the_last_checksum(tmp_path, monkeypatch):
    board, path = _saved(tmp_path, monkeypatch)
    path.write_bytes(path.read_bytes()[:-8])
    assert sc.load(tmp_path, board) is None


def test_cancelled_block_keeps_the_last_saved_file(tmp_path, monkeypatch):
    packet = _packet(tmp_path)
    assert sc.write(packet)
    old = packet.path.read_bytes()
    monkeypatch.setattr(sc, "_BLOCK", 8191)
    monkeypatch.setattr(sc.os, "cpu_count", lambda: 4)

    def cancel(*args, **kwargs):
        job = Future()
        job.cancel()
        return job

    monkeypatch.setattr(ThreadPoolExecutor, "submit", cancel)
    assert not sc.write(packet)
    assert packet.path.read_bytes() == old
    assert list(tmp_path.iterdir()) == [packet.path]


def test_reader_checks_every_checksum_and_length(tmp_path, monkeypatch):
    board, path = _saved(tmp_path, monkeypatch)
    data = path.read_bytes()
    with gzip.open(path, "rb") as f:
        sizes = [n for (n,) in struct.iter_unpack("<I", pickle.load(f)["gzip_members"])]
    assert len(sizes) > 3 and sum(sizes) == len(data)
    offset = 0
    for i, size in enumerate(sizes):
        offset += size
        if i in (0, 1, len(sizes) // 2, len(sizes) - 1):
            changed = bytearray(data)
            changed[offset - 8] ^= 1
            path.write_bytes(changed)
            assert sc.load(tmp_path, board) is None
    for bad in (data[:sizes[0]], data[:-1], data + b"x", data + gzip.compress(b"extra")):
        path.write_bytes(bad)
        assert sc.load(tmp_path, board) is None


def test_reader_rejects_a_corrupt_index_with_an_intact_header_crc(tmp_path, monkeypatch):
    board, path = _saved(tmp_path, monkeypatch)
    data = path.read_bytes()
    with gzip.open(path, "rb") as f:
        header = pickle.load(f)
    lengths = header["gzip_members"]
    offset, first, second = struct.unpack_from("<III", lengths)
    for a, b in ((0, first + second), (first - 1, second + 1), (first + 1, second - 1)):
        struct.pack_into("<II", lengths, 4, a, b)
        encoded = pickle.dumps(header, protocol=pickle.HIGHEST_PROTOCOL)
        head = zlib.compress(encoded, 0, wbits=31)
        assert len(head) == offset
        path.write_bytes(head + data[offset:])
        assert sc.load(tmp_path, board) is None


@pytest.mark.parametrize("body", [b"", b"abcd", b"x" * 8192])
def test_member_must_fit_exactly_one_block(monkeypatch, body):
    monkeypatch.setattr(sc, "_BLOCK", 8191)
    packed = gzip.compress(body)
    if body == b"abcd":
        assert sc._inflate(packed) == body
        packed += gzip.compress(b"trailing member")
    with pytest.raises(ValueError):
        sc._inflate(packed)


def test_changed_design_never_starts_decompression(tmp_path, monkeypatch):
    board, _ = _saved(tmp_path, monkeypatch)
    monkeypatch.setattr(sc, "design_key", lambda _: {"schema": 2})
    monkeypatch.setattr(sc, "_read_body", lambda *a: pytest.fail("read stale body"))
    assert sc.load(tmp_path, board) is None


def test_single_core_and_earlier_streams(tmp_path, monkeypatch):
    board, path = _saved(tmp_path, monkeypatch)
    with gzip.open(path, "rb") as f:
        header = pickle.load(f)
        body = f.read()
    header.pop("gzip_members")
    encoded = pickle.dumps(header, protocol=pickle.HIGHEST_PROTOCOL)
    monkeypatch.setattr(sc.os, "cpu_count", lambda: 1)
    monkeypatch.setattr(sc, "_ordered", lambda *a: pytest.fail("started workers"))
    assert sc.load(tmp_path, board) is not None
    monkeypatch.setattr(sc.os, "cpu_count", lambda: 8)
    for stream in (gzip.compress(encoded + body), gzip.compress(encoded) + gzip.compress(body)):
        path.write_bytes(stream)
        assert sc.load(tmp_path, board) is not None
        path.write_bytes(stream[:-1])
        assert sc.load(tmp_path, board) is None


def test_thread_failure_after_starting_keeps_block_order(tmp_path, monkeypatch):
    original = ThreadPoolExecutor.submit
    calls = 0

    def fail_after_two(pool, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls % 3 == 0:
            raise RuntimeError("no more threads")
        return original(pool, *args, **kwargs)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", fail_after_two)
    board, _ = _saved(tmp_path, monkeypatch)
    actual = sc.load(tmp_path, board)
    assert actual is not None and actual.analysis.payload == _packet(tmp_path).body
    assert calls == 9


def test_cancelled_read_does_not_touch_the_saved_result(tmp_path, monkeypatch):
    board, path = _saved(tmp_path, monkeypatch)
    data = path.read_bytes()

    def cancel(*args, **kwargs):
        job = Future()
        job.cancel()
        return job

    monkeypatch.setattr(ThreadPoolExecutor, "submit", cancel)
    assert sc.load(tmp_path, board) is None
    assert path.read_bytes() == data
