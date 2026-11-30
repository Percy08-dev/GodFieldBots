from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

from gf_common.checkpoint_mirror import own_checkpoint_mirror
from gf_common.domain import ContractError
from gf_models.arrays import sha256


@pytest.mark.parametrize('model', ['mlp', 'gru', 'transformer', 'structured'])
def test_live_inference_reads_only_its_mirrored_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    torch = pytest.importorskip('torch')
    from gf_models import pt

    directory = tmp_path / 'artifacts' / '000000'
    with own_checkpoint_mirror(tmp_path, limit=128 * 1024**2) as mirror:
        if model == 'structured':
            from gf_common.action_contract import engineering_contract
            from gf_models.structured_artifacts import load_inference
            from tests.test_structured_learning import learner_for
            learner = learner_for(synthetic_capacity=False)
            learner.save(directory)
            def load():
                return load_inference(directory, expected_digest=sha256(directory/'inference.json'),
                    model=learner.model, binding=learner.binding,
                    action_contract=engineering_contract(), purpose='component', synthetic_capacity=False)[0]
        elif model == 'mlp':
            from gf_models.config import MLPModelConfig
            from gf_models.mlp.model import load_artifact
            from gf_training.ppo_numeric import Learner
            learner = Learner(MLPModelConfig(), 17, 'cpu')
            learner.save(directory, 'a' * 64)
            def load():
                return load_artifact(directory, expected_digest=sha256(directory/'inference.json'))[0]
        else:
            from gf_models.config import GRUModelConfig, TransformerModelConfig
            from gf_models.sequence import load_artifact
            from gf_training.sequence_numeric import Learner
            config = GRUModelConfig() if model == 'gru' else TransformerModelConfig()
            learner = Learner(config, 17, 'cpu')
            learner.save(directory, 'a' * 64)
            def load():
                return load_artifact(directory, expected_digest=sha256(directory/'inference.json'))[0]
        opened = []
        actual_open = pt.open_pt

        @contextmanager
        def opened_payload(path, descriptor):
            opened.append(path)
            with actual_open(path, descriptor) as original:
                yield original

        monkeypatch.setattr(pt, 'open_pt', opened_payload)
        monkeypatch.setenv('GFB_VERIFY_HASHES', '1')
        loaded = load()
        assert opened == [mirror.directory / '000000' / 'weights.pt']
        for name, value in loaded.state_dict().items():
            assert torch.equal(value, learner.network.state_dict()[name])
        mirror.retain(set())
        with pytest.raises(ContractError, match='missing.*invocation checkpoint mirror'):
            load()
        assert opened == [mirror.directory / '000000' / 'weights.pt']


def test_cold_weight_import_is_one_original_read_and_closes_with_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip('torch')
    from gf_models import pt

    directory = tmp_path / 'artifacts/000002'
    directory.mkdir(parents=True)
    descriptor = pt.save_pt(directory, 'weights', {'value': torch.ones(2)})
    opened = []
    actual = pt.open_pt

    @contextmanager
    def record(path, info):
        opened.append(path)
        with actual(path, info) as original:
            yield original

    monkeypatch.setattr(pt, 'open_pt', record)
    with own_checkpoint_mirror(tmp_path, limit=32 * 1024**2) as mirror:
        pt.prepare_live_weights(directory, descriptor, allow_cold_import=True, deadline=float('inf'))
        pt.prepare_live_weights(directory, descriptor, allow_cold_import=True, deadline=float('inf'))
        assert torch.equal(pt.read_weights_pt(directory, descriptor)['value'], torch.ones(2))
        assert opened == [directory / 'weights.pt', mirror.directory / '000002/weights.pt']
    assert not mirror.directory.exists()


@pytest.mark.parametrize('replacement', ['mirror', 'resume'])
def test_commit_fence_requires_original_live_save_pair(tmp_path: Path, replacement: str) -> None:
    pytest.importorskip('torch')
    from gf_models.config import MLPModelConfig
    from gf_models.pt import require_live_checkpoint
    from gf_training.ppo_numeric import Learner

    directory = tmp_path / 'artifacts/000000'
    learner = Learner(MLPModelConfig(), 17, 'cpu')
    with own_checkpoint_mirror(tmp_path, limit=32 * 1024**2) as mirror:
        acknowledgement = learner.save(directory, 'a' * 64)
        require_live_checkpoint(directory, acknowledgement)
        path = (mirror.directory / '000000/weights.pt' if replacement == 'mirror'
            else directory / 'resume.pt')
        substitute = path.with_suffix('.foreign')
        substitute.write_bytes(path.read_bytes())
        substitute.replace(path)
        with pytest.raises(ContractError, match='differs'):
            require_live_checkpoint(directory, acknowledgement)
