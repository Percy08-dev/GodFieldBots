from __future__ import annotations

import hashlib
from compression import zstd
from pathlib import Path

import numpy as np
import pytest

from gf_common.domain import ContractError


@pytest.mark.parametrize('compress', [False, True])
def test_pt_save_hash_and_grouped_rollout(tmp_path: Path, compress: bool) -> None:
    pytest.importorskip('torch')
    from gf_models import pt

    arrays = {'z': np.arange(4, dtype=np.float32).reshape(2, 2),
        'a': np.empty((0, 2), dtype=np.float32), 'b': np.asarray(4, dtype=np.int64),
        'c': np.resize(np.arange(256, dtype=np.uint8), 128 * 1024 + 1)}
    grouped = pt.pack_rollout(arrays)
    assert len(grouped) == 3
    metadata = pt.save_pt(tmp_path, 'rollout', grouped, compress=compress)
    path = tmp_path / ('rollout.pt.zst' if compress else 'rollout.pt')
    assert list(tmp_path.iterdir()) == [path]
    stored = path.read_bytes()
    archive = {'archive_bytes': len(zstd.decompress(stored))} if compress else {}
    assert metadata == {'format': 'torch-weights-only-v1', 'file': path.name,
        'size': len(stored), 'tensor_bytes': 131097, 'sha256': hashlib.sha256(stored).hexdigest(), **archive}
    restored = pt.unpack_rollout(pt.read_pt(tmp_path, 'rollout', metadata, verify_hashes=True))
    assert set(restored) == set(arrays)
    for name, array in restored.items():
        assert array.shape == arrays[name].shape
        assert array.dtype == arrays[name].dtype
        assert not array.flags.writeable
        np.testing.assert_array_equal(array, arrays[name])


def test_hash_mode_and_size_always_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip('torch')
    from gf_models import pt

    metadata = pt.save_pt(tmp_path, 'weights', {'value': torch.tensor([1.0])})
    replacement = tmp_path / 'replacement'
    replacement.mkdir()
    substituted = pt.save_pt(replacement, 'weights', {'value': torch.tensor([2.0])})
    assert metadata['size'] == substituted['size']
    (replacement / 'weights.pt').replace(tmp_path / 'weights.pt')
    original = pt.sha256
    observed = []

    def count_hash(path, *args, **kwargs):
        assert kwargs['_source'].fileno() >= 0
        observed.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pt, 'sha256', count_hash)
    with pytest.raises(ContractError, match='hash mismatch'):
        pt.read_pt(tmp_path, 'weights', metadata, verify_hashes=True)
    assert observed == [tmp_path / 'weights.pt']
    monkeypatch.delenv('GFB_VERIFY_HASHES', raising=False)
    assert pt.read_pt(tmp_path, 'weights', metadata)['value'].item() == 2.0
    assert len(observed) == 1
    with pytest.raises(ContractError, match='size'):
        pt.read_pt(tmp_path, 'weights', {**metadata, 'size': metadata['size'] + 1})
    with pytest.raises(ContractError, match='unsupported neural persistence'):
        pt.inspect_pt(tmp_path, 'weights', {'arrays': {}, 'sha256': '0' * 64})


@pytest.mark.parametrize('compress', [False, True])
def test_incomplete_pt_save_never_installs_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compress: bool) -> None:
    torch = pytest.importorskip('torch')
    from gf_models import pt

    def write_then_fail(value, destination):
        destination.write(b'partial' * 1024**2)
        raise OSError('write failure')

    monkeypatch.setattr(torch, 'save', write_then_fail)
    with pytest.raises(OSError, match='write failure'):
        pt.save_pt(tmp_path, 'rollout' if compress else 'weights', {'value': torch.tensor([1.0])}, compress=compress)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('damage', ['short', 'long', 'truncated', 'invalid'])
def test_compressed_rollout_enforces_archive_size_and_eof(tmp_path: Path, damage: str) -> None:
    torch = pytest.importorskip('torch')
    from gf_models import pt

    metadata = pt.save_pt(tmp_path, 'rollout', {'value': torch.ones(128)}, compress=True)
    if damage in {'truncated', 'invalid'}:
        path = tmp_path / 'rollout.pt.zst'
        stored = path.read_bytes()
        stored = stored[:-1] if damage == 'truncated' else b'\x00' + stored[1:]
        path.write_bytes(stored)
        metadata.update(size=len(stored), sha256=hashlib.sha256(stored).hexdigest())
        expected_error = EOFError if damage == 'truncated' else zstd.ZstdError
    else:
        metadata['archive_bytes'] += -1 if damage == 'short' else 1
        expected_error = ContractError
    with pytest.raises(expected_error):
        pt.read_pt(tmp_path, 'rollout', metadata, verify_hashes=True)


@pytest.mark.parametrize('initial_steps', [0, 1])
@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_resume_matches_next_adam_update_and_rng(tmp_path: Path, initial_steps: int, device: str) -> None:
    torch = pytest.importorskip('torch')
    from gf_models import pt
    from gf_models.adam_state import capture_adam, restore_adam

    if device != 'cpu' and not torch.cuda.is_available():
        pytest.skip('requires the pinned CUDA Torch environment')
    torch.manual_seed(17)
    network = torch.nn.Linear(2, 1).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.003)
    shuffle = np.random.default_rng(82)

    def update(model, adam):
        adam.zero_grad(set_to_none=True)
        # Draw from the CPU and, for the CUDA case, its separate generator.
        x = torch.rand(2, 2).to(device) + torch.rand(2, 2, device=device)
        model(x).mean().backward()
        adam.step()

    if initial_steps:
        update(network, optimizer)
    weights = pt.save_pt(tmp_path, 'weights', {n: pt.cpu_tensor(t) for n, t in network.state_dict().items()})
    resume = pt.save_pt(tmp_path, 'resume', capture_adam(network, optimizer, shuffle, initial_steps, device))
    fixed = torch.ones(2, device=device)
    original_output = network(fixed)
    next_shuffle = shuffle.permutation(20)
    update(network, optimizer)

    restored = torch.nn.Linear(2, 1).to(device)
    restored.load_state_dict(pt.read_pt(tmp_path, 'weights', weights))
    assert torch.equal(restored(fixed), original_output)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.003)
    restored_shuffle = np.random.default_rng(0)
    state = pt.read_pt(tmp_path, 'resume', resume, verify_hashes=True)
    assert restore_adam(restored, restored_optimizer, restored_shuffle, state, device, steps=initial_steps) == initial_steps
    for idx, parameter in enumerate(restored.parameters()):
        if initial_steps:
            saved_step = state['optimizer']['state'][idx]['step']
            assert restored_optimizer.state[parameter]['step'].data_ptr() != saved_step.data_ptr()
    assert torch.equal(torch.get_rng_state(), state['torch_cpu_rng'])
    if device != 'cpu':
        for actual_rng, expected_rng in zip(torch.cuda.get_rng_state_all(), state['torch_cuda_rng'], strict=True):
            assert torch.equal(actual_rng, expected_rng)
    np.testing.assert_array_equal(restored_shuffle.permutation(20), next_shuffle)
    update(restored, restored_optimizer)
    for name, value in restored.state_dict().items():
        assert torch.equal(value, network.state_dict()[name])
    for parameter, original_parameter in zip(restored.parameters(), network.parameters(), strict=True):
        for name, value in restored_optimizer.state[parameter].items():
            assert torch.equal(value, optimizer.state[original_parameter][name])


def test_adam_rejects_parameter_id_permutation_with_equal_shapes() -> None:
    torch = pytest.importorskip('torch')
    from gf_models.adam_state import capture_adam, restore_adam

    class EqualShape(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.one = torch.nn.Parameter(torch.zeros(2))
            self.two = torch.nn.Parameter(torch.ones(2))

    net = EqualShape()
    opt = torch.optim.Adam(net.parameters())
    shuffle = np.random.default_rng(17)
    state = capture_adam(net, opt, shuffle, 0, 'cpu')
    state['optimizer']['param_groups'][0]['params'].reverse()
    with pytest.raises(ContractError, match='parameter order'):
        restore_adam(net, opt, shuffle, state, 'cpu', steps=0)


@pytest.mark.parametrize('corruption', ['missing', 'lagging'])
def test_legacy_resume_rejects_sparse_or_lagging_adam(tmp_path: Path, corruption: str) -> None:
    torch = pytest.importorskip('torch')
    from gf_models.arrays import atomic_json
    from gf_models.pt import read_pt
    from gf_training.ppo_state import restore_resume, save_resume
    from tests.neural_pt_support import rewrite_checkpoint_payload

    network = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(network.parameters())
    shuffle = np.random.default_rng(17)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        network(torch.ones(2)).sum().backward()
        optimizer.step()
    (tmp_path / 'inference.json').write_text('{}')
    descriptor = save_resume(tmp_path, network, optimizer, shuffle, 2, 'cpu')
    payload = read_pt(tmp_path, 'resume', descriptor)
    if corruption == 'missing':
        del payload['optimizer']['state'][0]
    else:
        payload['optimizer']['state'][0]['step'].fill_(1.)
    import json
    control = tmp_path / 'resume.json'
    manifest = json.loads(control.read_text())
    manifest['state'] = rewrite_checkpoint_payload(tmp_path, 'resume', payload)
    atomic_json(control, manifest)
    target = torch.optim.Adam(network.parameters())
    with pytest.raises(ContractError, match='Adam'):
        restore_resume(tmp_path, network, target, shuffle, 'cpu')
    assert not target.state


def test_cold_decoded_reservation_retires_without_cyclic_gc(tmp_path: Path) -> None:
    import gc
    from types import SimpleNamespace

    torch = pytest.importorskip('torch')
    from gf_common.artifacts import ArtifactPhaseAdmission
    from gf_models.pt import save_pt
    from gf_models.structured_sealed import SealedScan
    from gf_training.hpo_owned_restore import _decode_checkpoint
    from tests.test_hpo_owned_numeric import budget

    account = budget()
    scan = SealedScan(max_owned_bytes=1024**2, deadline=float('inf'))
    scan.phase = ArtifactPhaseAdmission(account, 1024**2)
    model = SimpleNamespace(resources=SimpleNamespace(max_owned_bytes=1024**2))
    metadata = save_pt(tmp_path, 'resume', {'nested': [{'value': torch.ones(3)}]})
    receipts = []
    enabled = gc.isenabled()
    gc.disable()
    try:
        payload = _decode_checkpoint(tmp_path, 'resume', metadata, model=model, scan=scan, decodes=receipts)
        assert account.used > 0 and not receipts[0].closed
        del payload
        assert receipts[0].closed and account.used == 0
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize('compress', [False, True])
def test_numeric_handoff_rejects_same_size_replacement(tmp_path: Path, compress: bool) -> None:
    from types import SimpleNamespace

    torch = pytest.importorskip('torch')
    from gf_models.pt import save_pt
    from gf_training.rust_player_source import RustPlayerSource

    identities: dict[str, tuple[int, ...]] = {}
    receipt = save_pt(tmp_path, 'rollout', {'row': torch.ones(1)}, identities=identities, compress=compress)
    path = tmp_path / receipt['file']
    replacement = tmp_path / 'foreign.pt'
    replacement.write_bytes(path.read_bytes())
    replacement.replace(path)
    source = RustPlayerSource.__new__(RustPlayerSource)
    source._plan = SimpleNamespace(execution_deadline=float('inf'))
    source._numeric_files = {path.name: receipt['sha256']}
    source._numeric_originals = {}
    try:
        with pytest.raises(ContractError, match='differs from the actual writer'):
            source._hold_numeric_files(tmp_path, {'data': receipt}, identities)
    finally:
        for original in source._numeric_originals.values():
            original.close()


def test_nonfinite_weights_never_publish_inference_control(tmp_path: Path) -> None:
    torch = pytest.importorskip('torch')
    from gf_models.config import MLPModelConfig
    from gf_models.mlp.model import make_network, save_artifact

    model = MLPModelConfig()
    network = make_network(model, 17)
    with torch.no_grad():
        next(network.parameters()).view(-1)[0] = torch.nan
    target = tmp_path / 'bad'
    with pytest.raises(ContractError):
        save_artifact(network, target, model, 'a' * 64)
    assert not target.exists()
