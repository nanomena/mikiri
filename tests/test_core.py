"""Exercise the native package reader and concurrent inference."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from mikiri import MikiriLibrary, MikiriModelHandle
from packages import manifest, package


def test_shared_model_has_isolated_workspaces(four_player: MikiriModelHandle) -> None:
    info = four_player.info
    steps = info.window + 1
    cells = np.full((steps, info.keys, info.slots), -1, dtype = np.int16)
    cells[:, :, 0] = np.arange(steps * info.keys).reshape(steps, info.keys)
    masks = np.zeros((steps, info.actions), dtype = bool)
    masks[:, [0, 20, 40, -4]] = True

    def run(offset: int) -> np.ndarray:
        frames = cells.copy()
        frames[:, :, 0] += offset
        return four_player.advance(four_player.new_ring(), frames, masks).logits

    expected = [run(i) for i in range(4)]
    assert not np.allclose(expected[0][:, 0], expected[1][:, 0])
    with ThreadPoolExecutor(max_workers = 4) as pool:
        for actual, reference in zip(pool.map(run, range(4)), expected, strict = True):
            np.testing.assert_allclose(actual, reference, rtol = 1e-6, atol = 1e-6)
            np.testing.assert_array_equal(actual.argmax(axis = 1), reference.argmax(axis = 1))


def test_library_reuses_scratch_across_models_and_threads(lib: MikiriLibrary) -> None:
    library = MikiriLibrary(lib.path)
    first = library.load_bytes(package(manifest(4, matrix_dtype = "fp32", outcome = True)))
    second = library.load_bytes(package(manifest(3, matrix_dtype = "bf16", outcome = False)))

    def read(model):
        info = model.info
        cells = np.full((3, info.keys, info.slots), -1, dtype = np.int16)
        masks = np.ones((3, info.actions), dtype = bool)
        return model.advance(model.new_ring(), cells, masks, with_outcome = info.has_outcome)

    before = read(first)
    scratch, = library._idle_workspaces
    with ThreadPoolExecutor(max_workers = 1) as pool:
        other = pool.submit(read, second).result()
    assert library._idle_workspaces == [scratch]
    second.close()
    second.close()
    assert library._idle_workspaces == [scratch]
    after = read(first)
    np.testing.assert_allclose(after.logits, before.logits, rtol = 1e-6, atol = 1e-6)
    np.testing.assert_allclose(after.outcome_tile_danger, before.outcome_tile_danger, rtol = 1e-6, atol = 1e-6)
    assert other.outcome_tile_danger is None
    first.close()
    assert library._idle_workspaces == []


def test_overlapping_calls_hold_exclusive_scratch_even_on_failure(lib: MikiriLibrary) -> None:
    library = MikiriLibrary(lib.path)
    model = library.load_bytes(package(manifest(4, matrix_dtype = "fp32", outcome = False)))
    with library._workspace() as first:
        with pytest.raises(RuntimeError, match = "interrupted"):
            with library._workspace() as second:
                assert first != second
                raise RuntimeError("interrupted")
        assert library._idle_workspaces == [second]
    assert set(library._idle_workspaces) == {first, second}
    model.close()
    assert library._idle_workspaces == []


@pytest.mark.parametrize("bad_rows", [[-1, 13, 22], [4, 13, 34], [1000, 13, 22]])
def test_rejects_out_of_range_red_tile_rows(lib: MikiriLibrary, bad_rows: list[int]) -> None:
    profile = manifest(4, matrix_dtype = "fp32", outcome = False)
    profile["riichi"]["red_tile_rows"] = bad_rows
    with pytest.raises(RuntimeError, match = "red_tile_rows"):
        lib.load_bytes(package(profile))


def test_rejects_mismatched_riichi_profile_geometry(lib: MikiriLibrary) -> None:
    profile = manifest(4, matrix_dtype = "fp32", outcome = False)
    profile["actor"]["slots"] = 1
    with pytest.raises(RuntimeError, match = "does not match fixed riichi-4p-2612 profile"):
        lib.load_bytes(package(profile))


def test_probe_and_advance_share_rotation(four_player: MikiriModelHandle) -> None:
    info = four_player.info
    ring = four_player.new_ring()
    cells = np.full((info.keys, info.slots), -1, dtype = np.int16)
    masks = np.ones(info.actions, dtype = bool)
    a = four_player.probe(ring, cells, masks)
    committed = four_player.advance(ring, cells, masks)
    np.testing.assert_allclose(committed.logits, a.logits, rtol = 1e-6, atol = 1e-6)


@pytest.mark.parametrize("players,dtype", [(3, "bf16"), (4, "fp32")])
@pytest.mark.parametrize("boundary", [2, 5])
def test_borrowed_ring_reattaches_in_place(lib, players, dtype, boundary):
    raw = package(manifest(players, matrix_dtype = dtype, outcome = False))
    model = lib.load_bytes(raw)
    info = model.info
    cells = np.full((boundary + 2, info.keys, info.slots), -1, dtype = np.int16)
    cells[:, :, 0] = np.arange(len(cells) * info.keys).reshape(len(cells), info.keys)
    masks = np.zeros((len(cells), info.actions), dtype = np.uint8)
    masks[:, [0, 20, 40, -4]] = 1
    backing = np.zeros(
        (info.layers, 2, info.keys * info.temporal_kv_heads, info.window - 1, info.temporal_head_dim),
        dtype = np.uint16 if info.is_bf16 else np.float32,
    )
    owned = model.new_ring()
    assert owned.storage_bytes == backing.nbytes
    borrowed = model.wrap_ring(backing, position = 0, model_sha256 = info.model_sha256)
    for ring in (owned, borrowed):
        model.advance(ring, cells[:boundary], masks[:boundary])
    position = borrowed.position
    assert position == boundary and np.any(backing)
    borrowed.close()
    worker = lib.load_bytes(raw)
    restored = worker.wrap_ring(backing, position = position, model_sha256 = info.model_sha256)
    assert restored.valid_length == min(boundary, info.window - 1)
    before = backing.copy()
    suffix = cells[boundary:], masks[boundary:]
    expected = model.advance(owned, *suffix)
    cloned = worker.advance(restored.clone(), *suffix)
    probe = worker.probe(restored, *suffix)
    np.testing.assert_array_equal(backing, before)
    continued = worker.advance(restored, *suffix)
    assert not np.array_equal(backing, before)
    for actual in (continued, cloned, probe):
        np.testing.assert_allclose(actual.logits, expected.logits, rtol = 1e-6, atol = 1e-6)
        np.testing.assert_allclose(actual.probabilities, expected.probabilities, rtol = 1e-6, atol = 1e-6)
        np.testing.assert_array_equal(actual.logits.argmax(axis = 1), expected.logits.argmax(axis = 1))


def test_model_identity_on_borrow_and_forward(lib, four_player):
    raw = bytearray(package(manifest(4, matrix_dtype = "fp32", outcome = False)))
    raw[-1] ^= 1
    other = lib.load_bytes(bytes(raw))
    info = four_player.info
    ring = four_player.new_ring()
    backing = np.zeros(ring.storage_bytes, dtype = np.uint8)
    with pytest.raises(RuntimeError, match = "different model"):
        other.wrap_ring(backing, position = 1, model_sha256 = info.model_sha256)
    with pytest.raises(RuntimeError, match = "byte size"):
        four_player.wrap_ring(backing[:-1], position = 0, model_sha256 = info.model_sha256)
    with pytest.raises(ValueError, match = "writable"):
        four_player.wrap_ring(backing[::2], position = 0, model_sha256 = info.model_sha256)
    cells = np.full((info.keys, info.slots), -1, dtype = np.int16)
    masks = np.ones(info.actions, dtype = np.uint8)
    for call in (other.advance, other.probe):
        with pytest.raises(RuntimeError, match = "different model"):
            call(ring, cells, masks)
    assert ring.position == 0


@pytest.mark.parametrize("players,dtype", [(3, "bf16"), (4, "fp32")])
def test_state_heads_on_idle_and_acting_rows(lib, players, dtype):
    model = lib.load_bytes(package(manifest(players, matrix_dtype = dtype, outcome = True)))
    info = model.info
    assert (info.value_support, info.value_bins, info.temperature_unit) == ((-6, 9), 64, 1 / 512)
    cells = np.full((2, info.keys, info.slots), -1, np.int16)
    cells[:, :, 0] = np.arange(2 * info.keys).reshape(2, info.keys)
    cells[1, -1, 0] += 1  # The fixture embeddings repeat after 31 rows.
    masks = np.zeros((2, info.actions), bool)
    masks[0, -1] = True
    masks[1, :3] = True
    ring = model.new_ring()
    read = model.probe(ring, cells, masks, with_outcome = True)
    assert ring.position == 0
    assert read.outcome_value_probs.shape == (2, 64) and read.outcome_temperature.shape == (2,)
    assert np.all(read.outcome_temperature > 0)
    np.testing.assert_allclose(read.outcome_value_probs.sum(-1), 1, atol = 1e-6)
    assert not np.allclose(read.outcome_value_probs[0], read.outcome_value_probs[1])
    batch = model.advance_batch([ring, model.new_ring()], np.stack([cells, cells]), np.stack([masks, masks]),
                                with_outcome = True)
    for field in ("outcome_value_probs", "outcome_temperature"):
        np.testing.assert_allclose(getattr(batch, field), np.stack([getattr(read, field)] * 2), atol = 1e-6)


@pytest.mark.parametrize("field", ["value_bins", "value_support", "temperature_unit", "temperature_outputs"])
def test_decoder_requires_state_heads(lib, field):
    profile = manifest(4, matrix_dtype = "fp32", outcome = True)
    raw = package(profile)
    damaged = raw.replace(field.encode(), b"x" * len(field))
    with pytest.raises(RuntimeError):
        lib.load_bytes(damaged)


@pytest.mark.parametrize("players,dtype,window", [(3, "bf16", 4), (4, "bf16", 4), (4, "fp32", 4), (4, "bf16", 17)])
def test_chunk_across_wrapped_history_matches_single_steps(lib, players, dtype, window):
    profile = manifest(players, matrix_dtype = dtype, outcome = True)
    profile["actor"]["window"] = window
    model = lib.load_bytes(package(profile))
    info = model.info
    prefix = info.window + 1
    cells = np.full((prefix + 8, info.keys, info.slots), -1, dtype = np.int16)
    cells[:, :, 0] = np.arange(len(cells) * info.keys).reshape(len(cells), info.keys)
    cells[:, -1, 1] = np.arange(len(cells))  # Break the 31-row period of the fixture embeddings.
    masks = np.ones((len(cells), info.actions), dtype = bool)
    ring = model.new_ring()
    model.advance(ring, cells[:prefix], masks[:prefix])
    reference = ring.clone()
    steps = [
        model.advance(reference, cells[i], masks[i], with_outcome = True)
        for i in range(prefix, len(cells))
    ]
    chunk = model.advance(ring, cells[prefix:], masks[prefix:], with_outcome = True)
    assert ring.position == reference.position == len(cells)
    for field in ("logits", "probabilities", "outcome_action_probs", "outcome_tile_danger",
                  "outcome_value_probs", "outcome_temperature"):
        expected = np.concatenate([getattr(step, field) for step in steps])
        np.testing.assert_allclose(getattr(chunk, field), expected, rtol = 1e-6, atol = 1e-6)
    np.testing.assert_array_equal(chunk.logits.argmax(axis = 1), [step.logits.argmax() for step in steps])
    for stream in (ring, reference):
        stream.close()
    model.close()
