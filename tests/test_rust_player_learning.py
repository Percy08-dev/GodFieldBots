"""Local learning ownership and normalized input contracts; no learning-quality claim."""

from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path

import pytest

from gf_common.domain import ContractError, canonical, digest
from gf_models.pt import payload_files
from tests.test_rust_player_config import (
    NORMAL_BASE,
    RUN_ID,
    campaign_raw,
    runtime,
)


def test_local_device_environment_matches_registry_visibility_without_cuda(monkeypatch):
    import os
    from types import SimpleNamespace

    from gf_training.rust_player_learning import _configure_device_environment
    for training, inference, visibility, expected in (
        ('cpu', 'cpu', None, ''),
        ('cuda:0', 'cuda:0', None, None),
        ('cuda:0', 'cpu', '0', '0'),
        ('cpu', 'cuda:0', '1', '1'),
    ):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
        config = SimpleNamespace(training=SimpleNamespace(device=training),
            model=SimpleNamespace(inference=SimpleNamespace(device=inference), cuda_visible_devices=visibility))
        assert _configure_device_environment(config) == (training != 'cpu' or inference != 'cpu')
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == expected
        assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'


def test_model3_operation_limit_refuses_before_parity_and_preserves_binding(monkeypatch):
    from dataclasses import asdict

    from tests.test_card_instance_learning import learner_for, rollout_for
    learner = learner_for()
    rollout = rollout_for(learner)
    original = asdict(learner.binding)
    shuffle = canonical(learner.shuffle.bit_generator.state)
    def forbidden(*args, **kwargs):
        raise AssertionError('parity ran before device capacity refusal')
    monkeypatch.setattr(learner, '_parity', forbidden)
    with pytest.raises(ContractError, match='device'):
        learner.update_with_device_limit(rollout, device_bytes=1)
    assert learner.steps == 0 and canonical(learner.shuffle.bit_generator.state) == shuffle
    assert asdict(learner.binding) == original


def source_handoff_data(local, rollout, monkeypatch, *, deadline=float('inf')):
    """Actual Source factory at isolated Raw handoff seam; no qualified Dataset."""
    from types import SimpleNamespace

    from gf_models.config import PPOTrainingConfig
    from gf_training.collection import CollectionPlan
    from gf_training.rust_player_source import RustEmptyCollection, RustPlayerSource
    parent = SimpleNamespace(generation=0, optimizer_steps=0, _learner=local.learner)
    registry = SimpleNamespace(local=local, hpo=False, failed=False, closed=False,
        state={'updates': 0, 'optimizer_steps': 0}, current=parent, pending=None,
        config=SimpleNamespace(training=PPOTrainingConfig()))
    plan = CollectionPlan((), {}, Path('.'), {'collection_generation': 0}, deadline, deadline)
    collection = SimpleNamespace(registry=registry, plan=plan, pack_verification=None)
    inspection = SimpleNamespace(collection=collection, registry=registry, plan=plan, parent=parent,
        originals=None, _manifest={}, _records=(), _accepted_decisions=len(rollout),
        _closure_counts={'natural': 16}, _missing_replays=[])
    monkeypatch.setattr(RustEmptyCollection, '_inspect', classmethod(lambda cls, actual: inspection))
    source = RustPlayerSource.project(collection)
    source.state, source._rollout = 'UPDATING', rollout
    return source


def test_owned_model3_kernel_matches_full_update_rng_adam_and_preflights_once(monkeypatch):
    import torch

    from tests.test_card_instance_learning import learner_for, rollout_for
    from tests.test_structured_learning import assert_same_learners
    owned, legacy = learner_for(), learner_for()
    rollout = rollout_for(owned)
    before = torch.get_rng_state().clone()
    expected = legacy.update(rollout)
    expected_rng = torch.get_rng_state().clone()
    torch.set_rng_state(before)
    actual_admit = owned.admit
    calls = []
    def admit(actual, **kwargs):
        assert actual is rollout and owned.steps == 0 and not owned.optimizer.state
        calls.append(actual)
        return actual_admit(actual, **kwargs)
    monkeypatch.setattr(owned, 'admit', admit)
    monkeypatch.setattr(owned, '_parity', lambda *a, **k: pytest.fail('trusted source repeated numerical parity'))
    actual = owned._update_owned_model3(rollout)
    assert calls == [rollout]
    assert actual['parity'] == {'status': 'not_run'}
    assert {key: value for key, value in actual.items() if key != 'parity'} == {
        key: value for key, value in expected.items() if key != 'parity'}
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert_same_learners(owned, legacy)
    assert getattr(owned, '_rust_operation_limit', None) is None


def test_actual_source_private_dispatch_uses_its_own_rollout_without_rehash(monkeypatch):
    from gf_training.rust_player_learning import LocalGameLearner
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, learner_for, rollout_for
    template = learner_for()
    local = LocalGameLearner(template.model, 17, template.binding, RESUME, actions=ACTIONS, rules=RULES)
    rollout = rollout_for(local.learner)
    source = source_handoff_data(local, rollout, monkeypatch)
    plan = source.plan
    with pytest.raises(AttributeError):
        source.plan = replace(plan, execution_deadline=0.)
    with pytest.raises(FrozenInstanceError):
        source.plan.execution_deadline = 0.
    assert source.plan is source.collection.plan is plan
    monkeypatch.setattr(source, 'require', lambda: pytest.fail('handoff repeated physical Source checks'))
    monkeypatch.setattr(local.learner, '_parity', lambda *a, **k: pytest.fail('handoff repeated numerical parity'))
    assert local._update_from_source(source)['parity'] == {'status': 'not_run'}
    assert local.learner.steps == 4


@pytest.mark.parametrize('fault', ['phase', 'pending', 'current', 'local', 'hpo', 'failed',
    'closed', 'generation', 'plan-generation', 'steps', 'state-steps', 'parent-learner',
    'collection-registry', 'collection-plan', 'foreign'])
def test_source_private_dispatch_refuses_wrong_live_binding_before_mutation(monkeypatch, fault):
    from gf_training.rust_player_learning import LocalGameLearner
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, learner_for, rollout_for
    template = learner_for()
    local = LocalGameLearner(template.model, 17, template.binding, RESUME, actions=ACTIONS, rules=RULES)
    rollout = rollout_for(local.learner)
    source = source_handoff_data(local, rollout, monkeypatch)
    if fault == 'phase': source.state = 'PERSISTED'
    elif fault == 'pending': source.registry.pending = object()
    elif fault == 'current': source.registry.current = object()
    elif fault == 'local': source.registry.local = object()
    elif fault == 'hpo': source.registry.hpo = True
    elif fault == 'failed': source.registry.failed = True
    elif fault == 'closed': source.registry.closed = True
    elif fault == 'generation': source.registry.state['updates'] = 1
    elif fault == 'plan-generation': source.plan.linkage['collection_generation'] = 1
    elif fault == 'steps': source.parent.optimizer_steps = 1
    elif fault == 'state-steps': source.registry.state['optimizer_steps'] = 1
    elif fault == 'parent-learner': source.parent._learner = object()
    elif fault == 'collection-registry': source.collection.registry = object()
    elif fault == 'collection-plan': source.collection.plan = object()
    elif fault == 'foreign': source = {'state': 'UPDATING'}
    before = canonical(local.learner.shuffle.bit_generator.state)
    with pytest.raises(ContractError):
        local._update_from_source(source)
    assert local.learner.steps == 0 and not local.learner.optimizer.state
    assert canonical(local.learner.shuffle.bit_generator.state) == before


def test_legacy_device_scope_none_cannot_match_an_omitted_owned_rollout(monkeypatch):
    from tests.test_card_instance_learning import learner_for
    learner = learner_for()
    def refuse(actual, **kwargs):
        assert actual is None
        raise ContractError('invalid rollout still admitted before frozen loop')
    monkeypatch.setattr(learner, 'admit', refuse)
    with pytest.raises(ContractError, match='invalid rollout still admitted'):
        learner.update_with_device_limit(None, device_bytes=10**9)
    assert learner.steps == 0 and not learner.optimizer.state
    assert getattr(learner, '_rust_operation_limit', None) is None


@pytest.mark.parametrize('fault', ['classification', 'natural', 'actions', 'capacity'])
def test_owned_model3_preflight_refuses_before_rng_adam_or_parameters_change(monkeypatch, fault):
    import torch

    from tests.test_card_instance_learning import learner_for, rollout_for
    learner = learner_for()
    rollout = rollout_for(learner)
    if fault == 'classification': rollout.input_binding['synthetic_capacity'] = True
    elif fault == 'natural': rollout.eligible = False
    elif fault == 'actions': rollout.action_config_hash = '0' * 64
    parameters = {name: value.clone() for name, value in learner.network.state_dict().items()}
    rng = torch.get_rng_state().clone()
    shuffle = canonical(learner.shuffle.bit_generator.state)
    monkeypatch.setattr(learner, '_parity', lambda *a, **k: pytest.fail('owned numerical parity was called'))
    with pytest.raises(ContractError):
        learner._update_owned_model3(rollout, device_bytes=1 if fault == 'capacity' else None)
    assert learner.steps == 0 and not learner.optimizer.state
    assert torch.equal(torch.get_rng_state(), rng)
    assert canonical(learner.shuffle.bit_generator.state) == shuffle
    for name, value in learner.network.state_dict().items():
        torch.testing.assert_close(value, parameters[name], rtol=0, atol=0)
    assert getattr(learner, '_rust_operation_limit', None) is None


def test_owned_model3_scope_is_exact_nonnested_and_cleared_after_exception(monkeypatch):
    from tests.test_card_instance_learning import learner_for, rollout_for
    learner = learner_for()
    rollout, foreign = rollout_for(learner), rollout_for(learner)
    explicit = []
    def full(actual, **kwargs):
        explicit.append(actual)
        return {'full': True}
    monkeypatch.setattr(learner, '_parity', full)
    def failure(actual):
        assert learner.parity(actual) == {'status': 'not_run'}
        assert learner.parity(foreign) == {'full': True}
        with pytest.raises(ContractError, match='non-nested'):
            learner._update_owned_model3(actual)
        with pytest.raises(ContractError, match='non-nested'):
            learner.update_with_device_limit(actual, device_bytes=10**9)
        raise ValueError('stopped numerical call')
    monkeypatch.setattr(learner, 'update', failure)
    with pytest.raises(ValueError, match='stopped numerical'):
        learner._update_owned_model3(rollout)
    assert getattr(learner, '_rust_operation_limit', None) is None
    assert learner.parity(rollout) == {'full': True}
    assert explicit == [foreign, rollout]


def test_source_bridge_failure_preserves_actual_device_hold_and_clears_numeric_scope(monkeypatch):
    from dataclasses import replace

    from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
    from gf_training.rust_player_learning import LocalGameLearner
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, learner_for, rollout_for
    template = learner_for()
    profile = CudaCheckpointProfile(template.model, replace(template.binding, device='cuda:0'), layout=template.network.layout)
    account = RustPlayerDeviceAccount(global_bytes=8 * 1024**3, learner_device='cpu', serving_device='cuda:0',
        learner_profile=profile, admitted_profiles=(profile,))
    local = LocalGameLearner(template.model, 17, template.binding, RESUME, actions=ACTIONS, rules=RULES,
        device_account=account)
    rollout = rollout_for(local.learner)
    source = source_handoff_data(local, rollout, monkeypatch)
    def fail(actual):
        assert local.learner._rust_operation_limit.owned_rollout is actual
        assert local.learner._rust_operation_limit.device_bytes is None
        raise ValueError('owned numerical failure')
    monkeypatch.setattr(local.learner, 'update', fail)
    with pytest.raises(ValueError, match='owned numerical failure'):
        local._update_from_source(source)
    hold = account._active
    assert hold.state == 'FAILED_HELD' and hold.owner is local and local._failed
    assert getattr(local.learner, '_rust_operation_limit', None) is None
    local.retire_device_failure()
    assert hold.state == 'FAILED_RETIRED' and account._poisoned


def test_source_consume_dispatches_owned_bridge_after_original_checks_and_admits_once(tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace

    from gf_common.group_pack import StorageSettings
    from gf_models.arrays import sha256
    from gf_training.group_pack_resources import StorageBudget
    from gf_training.group_pack_source import OriginalFile
    from gf_training.rust_player_learning import LocalGameLearner
    from gf_training.structured_rollout import _write_rollout
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, learner_for, rollout_for
    template = learner_for()
    local = LocalGameLearner(template.model, 17, template.binding, RESUME, actions=ACTIONS, rules=RULES)
    rollout = rollout_for(local.learner)
    source = source_handoff_data(local, rollout, monkeypatch, deadline=time.monotonic()+60)
    source.state = 'PERSISTED'
    source._records = tuple(episode.records for episode in rollout.episodes)
    source._episode_digests = source._digests()
    source.registry.directory = tmp_path
    source.registry.budget = StorageBudget(StorageSettings(), time.monotonic()+60)
    source.registry.config.actions = ACTIONS
    source.registry.config.preprocessing = SimpleNamespace(max_source_file_mib=64)
    numeric = tmp_path / 'numeric'
    metadata = _write_rollout(numeric, rollout)
    source._numeric_files = {**payload_files(metadata['data'], 'rollout'), 'rollout.json': sha256(numeric / 'rollout.json')}
    source._numeric_metadata = canonical(metadata)
    source._numeric_originals = {name: OriginalFile(numeric / name, source.plan.execution_deadline)
        for name in source.numeric_files}
    requirements = []
    def source_guard():
        requirements.append(source.state)
        assert source.state == 'PERSISTED'  # Bridge must not repeat physical require at UPDATING.
    monkeypatch.setattr(source, 'require', source_guard)
    actual_learning = rollout.require_learning
    admissions = []
    def learning():
        admissions.append(source.state)
        return actual_learning()
    monkeypatch.setattr(rollout, 'require_learning', learning)
    monkeypatch.setattr(local.learner, '_parity', lambda *a, **k: pytest.fail('source consume repeated parity'))
    try:
        metrics, pair = source.consume(tmp_path / 'artifacts/000001')
        assert source.state == 'SAVED' and local.learner.steps == 4
        assert metrics['parity'] == {'status': 'not_run'}
        assert requirements == ['PERSISTED'] and admissions == ['UPDATING']
        pair.require(local)
        assert source.registry.budget.used == 0
    finally:
        for original in source._numeric_originals.values(): original.close()


def test_model4_legacy_restore_digest_keyword_refuses_before_any_mutation(tmp_path):
    from tests.test_hpo_numeric import learner_for
    learner = learner_for()
    before = (learner.network, learner.optimizer, learner.steps, learner._owned_legacy, learner._owned_snapshot)
    shuffle = canonical(learner.shuffle.bit_generator.state)
    with pytest.raises(ContractError, match='held-policy'):
        learner.restore(tmp_path / 'not-read', expected_resume_sha256='a' * 64)
    assert (learner.network, learner.optimizer, learner.steps, learner._owned_legacy, learner._owned_snapshot) == before
    assert canonical(learner.shuffle.bit_generator.state) == shuffle


def test_model3_nonbinding_operation_scopes_preserve_exact_default_math():
    from dataclasses import asdict

    from tests.test_card_instance_learning import learner_for, rollout_for
    from tests.test_structured_learning import assert_same_learners
    scoped, legacy = learner_for(), learner_for()
    binding = asdict(scoped.binding)
    logical = min(scoped.model.resources.max_owned_bytes, scoped.binding.managed_budget_bytes)
    for limit in (logical, logical - 4096):
        rollout = rollout_for(scoped)
        expected = legacy.update(rollout)
        actual = scoped.update_with_device_limit(rollout, device_bytes=limit)
        assert actual == expected
        assert_same_learners(scoped, legacy)
        assert getattr(scoped, '_rust_operation_limit', None) is None
    assert asdict(scoped.binding) == binding


def test_model3_operation_scope_nesting_and_exception_reset_do_not_settle_account(monkeypatch):
    from gf_models.rust_player_device import RustPlayerDeviceAccount
    from tests.test_card_instance_learning import learner_for
    from tests.test_rust_player_device import checkpoint_profile
    learner = learner_for()
    profile = checkpoint_profile()
    account = RustPlayerDeviceAccount(global_bytes=10**9, learner_device='cuda:0', serving_device='cpu',
        learner_profile=profile, admitted_profiles=(profile,))
    hold = account.begin_update(logical_bytes=10**9, operation_id='component', generation=1)
    def failed_update(rollout):
        assert learner._rust_operation_limit.device_bytes == hold.device_bytes
        with pytest.raises(ContractError, match='non-nested'):
            learner.update_with_device_limit(rollout, device_bytes=hold.device_bytes - 1)
        raise ValueError('numerical failure')
    monkeypatch.setattr(learner, 'update', failed_update)
    def invoke():
        try:
            learner.update_with_device_limit(None, device_bytes=hold.device_bytes)
        except ValueError as error:
            hold.fail(error)
    invoke()
    assert getattr(learner, '_rust_operation_limit', None) is None
    assert hold.state == 'FAILED_HELD' and account._active is hold
    hold.retire_failed(gpu_settled=True)  # Pure accounting test, no CUDA work.
    assert hold.state == 'FAILED_RETIRED'


def test_local_cpu_learner_cuda_serving_emits_plan_without_cpu_numeric_cap(monkeypatch):
    from dataclasses import replace

    from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
    from gf_training.rust_player_learning import LocalGameLearner
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, learner_for, rollout_for
    template = learner_for()
    profile = CudaCheckpointProfile(template.model, replace(template.binding, device='cuda:0'), layout=template.network.layout)
    account = RustPlayerDeviceAccount(global_bytes=8 * 1024**3, learner_device='cpu', serving_device='cuda:0',
        learner_profile=profile, admitted_profiles=(profile,))
    local = LocalGameLearner(template.model, 17, template.binding, RESUME, actions=ACTIONS, rules=RULES,
        device_account=account)
    actual = local.learner.update
    calls = []
    def unchanged(batch, **kwargs):
        calls.append(kwargs)
        return actual(batch, **kwargs)
    monkeypatch.setattr(local.learner, 'update', unchanged)
    local.update(rollout_for(local.learner))
    assert calls == [{}]
    plan = local.last_device_plan
    assert plan.learner_device == 'cpu' and plan.serving_device == 'cuda:0'
    assert plan.device_bytes == plan.learner_fixed_bytes == plan.post_update_learner_tensor_bytes == 0
    assert plan.publication_network_bytes == profile.network_bytes
    assert account._active is None


def test_local_account_role_mismatch_refuses_before_numerical_constructor(monkeypatch):
    from dataclasses import replace

    from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
    from gf_training import structured_numeric
    from gf_training.rust_player_learning import LocalGameLearner
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, learner_for
    template = learner_for()
    profile = CudaCheckpointProfile(template.model, replace(template.binding, device='cuda:0'), layout=template.network.layout)
    account = RustPlayerDeviceAccount(global_bytes=8 * 1024**3, learner_device='cuda:0', serving_device='cpu',
        learner_profile=profile, admitted_profiles=(profile,))
    def forbidden(*args, **kwargs):
        raise AssertionError('constructor ran with mismatched accounting role')
    monkeypatch.setattr(structured_numeric, 'GameLearner', forbidden)
    with pytest.raises(ContractError, match='role'):
        LocalGameLearner(template.model, 17, template.binding, RESUME,
            actions=ACTIONS, rules=RULES, device_account=account)


def test_local_numerical_failure_keeps_account_owner_until_positive_settlement(monkeypatch):
    from dataclasses import replace

    from gf_models.rust_player_device import CudaCheckpointProfile, RustPlayerDeviceAccount
    from gf_training.rust_player_learning import LocalGameLearner
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, learner_for
    template = learner_for()
    profile = CudaCheckpointProfile(template.model, replace(template.binding, device='cuda:0'), layout=template.network.layout)
    account = RustPlayerDeviceAccount(global_bytes=8 * 1024**3, learner_device='cpu', serving_device='cuda:0',
        learner_profile=profile, admitted_profiles=(profile,))
    local = LocalGameLearner(template.model, 17, template.binding, RESUME, actions=ACTIONS, rules=RULES,
        device_account=account)
    def fail(*args):
        raise ValueError('actual local numerical failure')
    monkeypatch.setattr(local.learner, 'update', fail)
    with pytest.raises(ValueError):
        local.update(None)
    hold = account._active
    assert hold.state == 'FAILED_HELD' and hold.owner is local and local._failed
    local.retire_device_failure()
    assert hold.state == 'FAILED_RETIRED' and account._poisoned
    with pytest.raises(ContractError):
        local.update(None)


@pytest.mark.parametrize('learner_device,serving_device', [('cpu', 'cpu'), ('cpu', 'cuda:0'), ('cuda:0', 'cpu'), ('cuda:0', 'cuda:0')])
def test_actual_self_pool_account_profiles_before_init_without_component_d_guard(learner_device, serving_device):
    from dataclasses import replace
    from types import SimpleNamespace

    from gf_models.structured_binding import inference_model
    from gf_training.rust_player_learning import _configured_device_account
    from tests.test_rust_player_device import checkpoint_profile
    profile = checkpoint_profile()
    configured = SimpleNamespace(inference=replace(profile.binding, device=serving_device),
        architecture=lambda **kwargs: profile.model)
    config = SimpleNamespace(model=configured, training=SimpleNamespace(device=learner_device))
    account = _configured_device_account(config, global_bytes=8 * 1024**3,
        saved_models=(inference_model(profile.model),))
    if learner_device == serving_device == 'cpu':
        assert account is None
    else:
        assert account.learner_device == learner_device and account.serving_device == serving_device
        # A partial-D resume or another legitimate generation is now planned
        # from actual state; no D64/max2/component-only future reservation.
        operation = account.begin_update(logical_bytes=10**9, operation_id='source', generation=3)
        assert operation.plan.generation == 3
        operation.complete()
        wrong = inference_model(profile.model) | {'model_id': 'gru'}
        with pytest.raises(ContractError, match='self-pool'):
            _configured_device_account(config, global_bytes=8 * 1024**3, saved_models=(wrong,))


def test_model4_owned_operation_limit_precedes_batch_dispatch_and_is_per_call(tmp_path):
    from dataclasses import asdict

    from gf_training.hpo_collection import selection_for_counts
    from gf_training.hpo_owned_rollout import encode_owned_batch
    from tests.test_card_instance_learning import ACTIONS, RULES
    from tests.test_hpo_numeric import learner_for
    from tests.test_hpo_owned_numeric import captured_record
    learner = learner_for()
    batch, owner, plan, snapshot, account, _ = captured_record(learner)
    selection = selection_for_counts((3,), learning_seed=17, batch=0, decision_budget=2, used_before=0)
    numeric = encode_owned_batch(batch, owner=owner, plan=plan, snapshot_owner=snapshot,
        model=learner.model, training=learner.training, actions=ACTIONS, rules=RULES,
        selected_locations=tuple((0, index) for index in selection['indices']), selection=selection, budget=account)
    numeric.persist(tmp_path / 'numeric')
    binding = asdict(learner.binding)
    original = learner._training_device_bytes, learner._training_reservation_bytes
    shuffle = canonical(learner.shuffle.bit_generator.state)
    try:
        with pytest.raises(ContractError):
            learner.update_owned(numeric, _device_bytes=1)
        assert learner.steps == 0 and numeric._state == 'PERSISTED'
        assert canonical(learner.shuffle.bit_generator.state) == shuffle
        result = learner.update_owned(numeric, _device_bytes=learner._training_reservation_bytes)
        assert result['optimizer_steps'] > 0
        assert asdict(learner.binding) == binding
        assert (learner._training_device_bytes, learner._training_reservation_bytes) == original
    finally:
        numeric.close()
        batch.close()
        snapshot.close()


def test_model4_two_operation_limits_stay_fixed_through_group_forward(monkeypatch):
    from dataclasses import asdict

    from gf_training import hpo_update_execution
    from tests.test_hpo_numeric import learner_for, rollout_for
    learner = learner_for()
    before = learner._training_device_bytes, learner._training_reservation_bytes, asdict(learner.binding)
    actual_groups, actual_forward = hpo_update_execution.execution_groups, hpo_update_execution.group_forward
    seen = []
    def groups(*args, **kwargs):
        seen.append(kwargs['_device_bytes'])
        return actual_groups(*args, **kwargs)
    def forward(*args, **kwargs):
        seen.append(kwargs['_device_bytes'])
        return actual_forward(*args, **kwargs)
    monkeypatch.setattr(hpo_update_execution, 'execution_groups', groups)
    monkeypatch.setattr(hpo_update_execution, 'group_forward', forward)
    for cap in (learner._training_reservation_bytes, learner._training_reservation_bytes - 4096):
        seen.clear()
        learner.update(rollout_for(learner), _device_bytes=cap)
        assert seen and all(value == cap for value in seen)
    assert (learner._training_device_bytes, learner._training_reservation_bytes, asdict(learner.binding)) == before


@pytest.mark.parametrize('http_status', [None, 'archived', 'settlement_unconfirmed'])
def test_failed_local_close_still_attempts_other_actual_cleanup_boundaries(tmp_path, http_status):
    import asyncio
    import time
    from types import SimpleNamespace

    from gf_training.lineage import run_lock
    from gf_training.rust_player_learning import RustGameOperations
    calls = []
    class Server:
        def __init__(self, name, failed=False):
            self.name, self.failed = name, failed
            self.stopped = False
            self.process = SimpleNamespace(returncode=0)
            self.drainers = []
        async def stop(self):
            calls.append(self.name)
            if self.failed:
                raise OSError('server close is uncertain')
            self.stopped = True
            return {}
    class Writer:
        _sealed = True
        directory = tmp_path
        def join(self):
            calls.append('writer')
            return {'joined': True}
    class Runtime:
        _holds, _active_routes = {}, {}
        dispatcher = SimpleNamespace(checkpoint_references=dict)
        def cancel(self, reason):
            calls.append('cancel')
        def quiesce(self):
            calls.append('quiesce')
        def join(self):
            calls.append('native')
            return {'joined': True}
    # Cleanup-only partial coordinator with I/O doubles; it cannot issue Source,
    # retirement records, admission or Prepared. Actual lock owner stays live.
    ops = RustGameOperations.__new__(RustGameOperations)
    ops.admission = SimpleNamespace(observation={'invocation_id': 'inv', 'run_id': 'run'})
    ops.registry = SimpleNamespace(pending=None, service=SimpleNamespace(device='cpu', references={}))
    receipt = {'executed': {'pid': 1, 'start_time': 1}}
    second = Server('second')
    stage = tmp_path / 'private-http'
    if http_status is not None:
        second.http_capture = SimpleNamespace(directory=stage)
    async def settle_http(server, *, deadline, abnormal):
        assert server is second and server.stopped and abnormal
        calls.append('http-settle')
        return {'status': http_status, 'residual': str(stage)}
    ops.collector = SimpleNamespace(runtime=Runtime(), current=None, server_history=[
        {'server': Server('first', True), 'runtime_evidence': receipt},
        {'server': second, 'runtime_evidence': receipt}],
        _matches=SimpleNamespace(settle_http=settle_http), cleanup_deadline=time.monotonic()+30,
        writer_history=[{'writer': Writer(), 'descriptor_sha256': None}],
        retire_work=lambda error: calls.append('work-retire'))
    local = SimpleNamespace(learner=SimpleNamespace(synchronize=lambda: calls.append('fence')))
    with run_lock(tmp_path) as owner:
        ops._ownership = owner
        with pytest.raises(OSError, match='uncertain') as failed:
            asyncio.run(ops.close_local(local, deadline=time.monotonic() + 30))
        expected_http = [] if http_status is None else ['http-settle']
        assert calls == ['first', 'second', *expected_http, 'writer', 'work-retire', 'quiesce', 'native', 'fence']
        if http_status == 'settlement_unconfirmed':
            assert any(str(stage) in note for note in failed.value.__notes__)
        assert failed.value.cleanup_owner is ops
        assert ops.host_health['errors'] and not ops.host_health['servers_joined']
        assert ops.host_health['writers_joined'] and ops.host_health['actors_joined']
        assert not ops.host_health['buffers_released']


@pytest.mark.parametrize('used', [32, 64])
def test_generic_resume_counts_actual_two_caches_and_next_publication(used):
    from pathlib import Path

    from gf_training.rust_player_learning import RustHpoOperations, _configured_device_account
    from tests.test_rust_player_spine import prepare_exec_hpo
    _, _, loaded = prepare_exec_hpo(Path('unused-no-host'), config_only=True)
    config = loaded.config
    ops = RustHpoOperations.__new__(RustHpoOperations)
    ops.stop_reason = None
    state = {'updates': 1, 'used_decisions': used}
    if used == 64:
        assert ops.stop(state, config, 0, 1., 2., 1.5)
        return  # Exact D has no further update/publication, preserving real B behavior.
    assert not ops.stop(state, config, 0, 1., 2., 1.5)
    account = _configured_device_account(config, global_bytes=12 * 1024**3)
    profile = account.learner_profile
    for name, pointer in (('G0', 1), ('G1', 2)):
        account.observe_cache(name, profile, {('cuda', 0, pointer, profile.network_bytes): profile.network_bytes})
    update = account.begin_update(logical_bytes=3 * 1024**3, operation_id='resume', generation=2)
    assert update.plan.retained_cache_tensor_bytes == 2 * profile.network_bytes
    assert update.plan.publication_network_bytes == profile.network_bytes
    update.complete()
    required = profile.fixed_bytes + 4 * profile.parameter_bytes + profile.position_bytes + 3 * profile.network_bytes
    tight = _configured_device_account(config, global_bytes=required - 1)
    for name, pointer in (('G0', 1), ('G1', 2)):
        tight.observe_cache(name, profile, {('cuda', 0, pointer, profile.network_bytes): profile.network_bytes})
    with pytest.raises(ContractError, match='publication'):
        tight.begin_update(logical_bytes=3 * 1024**3, operation_id='resume', generation=2)


def test_model3_restore_binds_actual_resume_metadata_before_publication(tmp_path):
    import json

    from gf_models.arrays import sha256
    from tests.test_card_instance_learning import learner_for, rollout_for
    source = learner_for()
    source.update(rollout_for(source))
    path = tmp_path / 'saved'
    source.save(path)
    held = sha256(path / 'resume.json')
    resume = json.loads((path / 'resume.json').read_bytes())
    resume['producer']['code_revision'] = 'a' * 40
    (path / 'resume.json').write_text(canonical(resume) + '\n')
    target = learner_for()
    network, optimizer = target.network, target.optimizer
    with pytest.raises(ContractError):
        target.restore(path, expected_resume_sha256=held)
    assert target.network is network and target.optimizer is optimizer and target.steps == 0
    target.restore(path)  # Otherwise valid metadata and legacy omitted default.
    assert target.steps == source.steps


def test_model3_restore_binds_second_materializing_read_and_matching_restore(tmp_path, monkeypatch):
    import json

    import numpy as np

    from gf_models import structured_artifacts as artifacts
    from gf_models.arrays import sha256
    from tests.test_card_instance_learning import learner_for, rollout_for
    from tests.test_structured_learning import assert_same_learners
    source = learner_for()
    source.update(rollout_for(source))
    path = tmp_path / 'saved'
    source.save(path)
    original_bytes = (path / 'resume.json').read_bytes()
    held = sha256(path / 'resume.json')
    target = learner_for()
    target.restore(path, expected_resume_sha256=held)
    assert_same_learners(source, target)
    from gf_models.pt import read_pt
    expected_rng = read_pt(path, 'resume', json.loads(original_bytes)['state'])['torch_cpu_rng'].numpy()
    np.testing.assert_array_equal(target.torch.get_rng_state().numpy(), expected_rng)
    actual_read = artifacts.read_json
    calls = []
    def mutate_between_reads(location, **kwargs):
        value = actual_read(location, **kwargs)
        if location == path / 'resume.json':
            calls.append(kwargs.get('expected_digest'))
            if len(calls) == 1:
                changed = dict(value)
                changed['optimizer_steps'] += 1
                (path / 'resume.json').write_text(canonical(changed) + '\n')
        return value
    monkeypatch.setattr(artifacts, 'read_json', mutate_between_reads)
    network, optimizer, steps = target.network, target.optimizer, target.steps
    with pytest.raises(ContractError):
        target.restore(path, expected_resume_sha256=held)
    assert calls == [held]
    assert target.network is network and target.optimizer is optimizer and target.steps == steps
    (path / 'resume.json').write_bytes(original_bytes)


def test_normal_effective_input_is_exact_typed_and_actual_provenance(tmp_path):
    from gf_cli import config

    original = config.load_config(NORMAL_BASE, {"run": {"player_runtime": runtime()}})
    path = tmp_path / "effective-config.json"
    path.write_text(canonical(original.effective))
    loaded = config.load_rust_player_effective(path, expected_sha256=original.sha256)
    assert canonical(asdict(loaded.config)) == canonical(original.effective)
    assert loaded.sha256 == original.sha256
    assert loaded.inputs == ({"path": str(path), "sha256": original.sha256},)


def test_hpo_effective_input_preserves_own_projection_bounds(tmp_path):
    from gf_cli import config
    from gf_cli.hpo_config import campaign_config, materialize_hpo_run
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_training.hpo_config import effective_settings

    raw = campaign_raw()
    raw["operating"]["max_updates"] = 10001
    raw["storage"]["destination_capacity_bytes"] = 32 * 1024**3
    campaign = campaign_config(raw, origin=tmp_path)
    settings = effective_settings(campaign.config.model, campaign.config.training, {}, layout=layout)
    original = materialize_hpo_run(campaign, settings, learning_seed=17, run_id=RUN_ID)
    path = tmp_path / "effective-config.json"
    path.write_text(canonical(original.effective))
    loaded = config.load_rust_player_effective(path, expected_sha256=original.sha256)
    assert canonical(asdict(loaded.config)) == canonical(original.effective)
    assert loaded.config.training.max_updates == 10001
    assert loaded.config.training.max_owned_bytes == 32 * 1024**3


@pytest.mark.parametrize("source_mib,accepted", [(12288, True), (12289, False), (16384, False)])
def test_fix2_hpo_full_file_obeys_existing_source_codec_boundary(tmp_path, source_mib, accepted):
    from gf_cli.config import load_rust_player_effective
    from gf_cli.hpo_config import campaign_config, materialize_hpo_run
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_training.hpo_config import effective_settings

    campaign = campaign_config(campaign_raw(), origin=tmp_path)
    settings = effective_settings(campaign.config.model, campaign.config.training, {}, layout=layout)
    value = materialize_hpo_run(campaign, settings, learning_seed=17, run_id=RUN_ID).effective
    value["preprocessing"]["memory_budget_mib"] = source_mib
    value["hpo_spec"]["operating"]["source_budget_bytes"] = 16 * 1024**3
    path = tmp_path / "effective-config.json"
    path.write_text(canonical(value))
    if accepted:
        loaded = load_rust_player_effective(path, expected_sha256=digest(value))
        assert loaded.config.preprocessing.memory_budget_mib == source_mib
    else:
        with pytest.raises(ContractError, match="12GiB"):
            load_rust_player_effective(path, expected_sha256=digest(value))


def test_fix2_hpo_full_file_requires_positive_evaluation_bootstrap(tmp_path):
    from gf_cli.config import load_rust_player_effective
    from gf_cli.hpo_config import campaign_config, materialize_hpo_run
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_training.hpo_config import effective_settings

    campaign = campaign_config(campaign_raw(), origin=tmp_path)
    settings = effective_settings(campaign.config.model, campaign.config.training, {}, layout=layout)
    value = materialize_hpo_run(campaign, settings, learning_seed=17, run_id=RUN_ID).effective
    value["evaluation"]["bootstrap_samples"] = 0
    path = tmp_path / "effective-config.json"
    path.write_text(canonical(value))
    with pytest.raises(ContractError):
        load_rust_player_effective(path, expected_sha256=digest(value))


@pytest.mark.parametrize("full_file", [False, True])
def test_fix2_unsupported_actions2_rust_profile_is_controlled_error(tmp_path, full_file):
    from gf_cli.config import (
        GroupPackExperimentConfig,
        GroupPackStorageConfig,
        ServerConfig,
        _normalized_config,
        load_config,
        load_rust_player_effective,
    )
    from gf_common.action_contract import engineering_contract
    from gf_common.preprocessing import PreparationConfig
    from gf_common.structured import ActionConfigV2
    from gf_models.config import ModelConfig
    from gf_models.structured_binding import model_defaults_v2

    base = load_config(NORMAL_BASE, {"run": {"player_runtime": runtime()}}).config
    unsupported = GroupPackExperimentConfig(run=base.run,
        server=ServerConfig(binary=base.server.binary, config=base.server.config,
            fixed_seed_experiment=True), actions=ActionConfigV2(action_contract=engineering_contract()),
        model=model_defaults_v2(), opponent=ModelConfig(model_id="random"), training=base.training,
        preprocessing=PreparationConfig(reader="structured-v1"), storage=GroupPackStorageConfig())
    value = asdict(unsupported)
    with pytest.raises(ContractError):
        if full_file:
            path = tmp_path / "effective-config.json"
            path.write_text(canonical(value))
            load_rust_player_effective(path, expected_sha256=digest(value))
        else:
            _normalized_config(value, data=value, inputs=())


@pytest.mark.parametrize("field,value", [
    ("server.simulator_revision", "unreviewed-simulator-revision"),
    ("server.gameplay_api", "v1"), ("server.fixed_seed_experiment", False),
    ("server.external_url", "http://127.0.0.1:1234"),
    ("server.transport_retries", 3), ("server.expected_fingerprint", "wrong"),
    ("preprocessing.reader", "legacy"), ("run.name", "bad/path"),
    ("run.seeds", ["not-uuid"]), ("run.sampling_seeds", [-1]),
    ("run.pairs_per_seed", 0), ("run.max_decisions", 0),
    ("model.checkpoint", "/tmp/preexisting"), ("model.inference.max_candidates", 1),
    ("opponent", "gru"),
    ("run.name", "not-a-run-uuid"), ("run.output_dir", "/tmp/foreign-output"),
    ("hpo_spec.storage.numeric_root", "/tmp/foreign-numeric"),
    ("hpo_spec.storage.originals_root", "/tmp/foreign-originals"),
    ("hpo_spec.operating.collector_budget_bytes", 1),
    ("hpo_spec.operating.source_budget_bytes", 1),
    ("hpo_spec.operating.save_budget_bytes", 1),
])
def test_fix1_hpo_canonical_file_rejects_unsupported_crossfield_profiles(tmp_path, field, value):
    from gf_cli.config import load_rust_player_effective
    from gf_cli.hpo_config import campaign_config, materialize_hpo_run
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_models.structured_binding import model_defaults_v3
    from gf_training.hpo_config import effective_settings

    campaign = campaign_config(campaign_raw(), origin=tmp_path)
    settings = effective_settings(campaign.config.model, campaign.config.training, {}, layout=layout)
    effective = materialize_hpo_run(campaign, settings, learning_seed=17, run_id=RUN_ID).effective
    if field == "opponent":
        effective[field] = asdict(model_defaults_v3(value))
    else:
        table, name = field.split(".", 1)
        if "." in name:
            parent, name = name.split(".")
            effective[table][parent][name] = value
        else:
            effective[table][name] = value
    path = tmp_path / "effective-config.json"
    path.write_text(canonical(effective))
    with pytest.raises(ContractError):
        load_rust_player_effective(path, expected_sha256=digest(effective))


@pytest.mark.parametrize("change", ["newline", "missing", "relative", "wrong_hash"])
def test_effective_input_refuses_changed_or_noncanonical_document(tmp_path, change):
    from gf_cli import config

    original = config.load_config(NORMAL_BASE, {"run": {"player_runtime": runtime()}})
    value = original.effective
    if change == "missing":
        del value["run"]["max_decisions"]
    elif change == "relative":
        value["run"]["output_dir"] = "relative"
    path = tmp_path / "effective-config.json"
    path.write_text(canonical(value) + ("\n" if change == "newline" else ""))
    with pytest.raises(ContractError):
        config.load_rust_player_effective(
            path, expected_sha256="0" * 64 if change == "wrong_hash" else digest(value)
        )


@pytest.mark.parametrize("malformed", ["nan", "invalid_hpo", "unknown_hpo"])
def test_effective_input_rejects_malformed_runtime_and_unknown_hpo_before_optional_use(tmp_path, malformed):
    import hashlib

    from gf_cli import config

    original = config.load_config(NORMAL_BASE, {"run": {"player_runtime": runtime()}})
    value = original.effective
    if malformed == "invalid_hpo":
        value["hpo_spec"] = []
    elif malformed == "unknown_hpo":
        value["hpo_spec"] = {"schema_version": 7}
    raw = canonical(value).encode()
    if malformed == "nan":
        raw = raw.replace(b'"formation_wait_ms":0.0', b'"formation_wait_ms":NaN')
    path = tmp_path / "effective-config.json"
    path.write_bytes(raw)
    with pytest.raises(ContractError):
        config.load_rust_player_effective(path, expected_sha256=hashlib.sha256(raw).hexdigest())


def test_run_transfer_requires_actual_control_and_preserves_original_owner(tmp_path):
    from gf_training import lineage

    with lineage.run_lock(tmp_path) as ownership:
        with pytest.raises(ContractError, match="authenticated"):
            lineage.transfer_run_lock(ownership, object())
        assert lineage.require_hpo_run_owner(tmp_path, ownership) is ownership
    with lineage.run_lock(tmp_path):
        pass


def test_borrowed_run_owner_requires_actual_control_not_fd_or_receipt(tmp_path):
    from gf_training import lineage

    with (
        lineage.run_lock(tmp_path) as ownership,
        pytest.raises(ContractError, match="authenticated"),
        lineage.borrow_run_lock(tmp_path, {"token": ownership.token}),
    ):
        pass


def test_fixed_bootstrap_passes_real_loaded_configuration_by_keyword(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gf_cli import config, rust_player_host

    original = config.load_config(NORMAL_BASE, {"run": {"player_runtime": runtime()}})
    path = tmp_path / "effective-config.json"
    path.write_text(canonical(original.effective))
    received = []

    def handler(control, operation, *, loaded):
        received.append(loaded)

    monkeypatch.setattr(rust_player_host.importlib, "import_module",
        lambda _name: SimpleNamespace(run_ordinary=handler))
    operation = {"operation_type": "ordinary-train", "config_path": str(path),
        "config_sha256": original.sha256}
    rust_player_host._dispatch(SimpleNamespace(operation=operation, initial_operation=operation), "host")
    assert len(received) == 1 and received[0].config == original.config
    assert received[0].inputs == ({"path": str(path), "sha256": original.sha256},)


def test_local_model3_update_save_restore_matches_current_numeric(tmp_path):
    import torch

    from gf_training import rust_player_learning as local
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, learner_for, rollout_for
    from tests.test_structured_learning import assert_same_learners

    current = learner_for()
    owner = local.LocalGameLearner(current.model, 17, current.binding, RESUME,
        actions=ACTIONS, rules=RULES)
    batch = rollout_for(current)
    expected = current.update(batch)
    expected_rng = torch.get_rng_state().clone()
    actual = owner.update(batch)
    assert actual == expected
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert_same_learners(current, owner.learner)
    saved = owner.save(tmp_path / "pair")
    assert saved.directory == tmp_path / "pair"
    saved.require(owner)
    restored = local.LocalGameLearner(current.model, 19, current.binding, RESUME,
        actions=ACTIONS, rules=RULES)
    restored.restore(saved.directory)
    assert_same_learners(current, restored.learner)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    with pytest.raises(ContractError):
        saved.require(restored)


def test_local_cuda_requires_actual_admission_before_torch_allocation():
    from dataclasses import replace

    from gf_training import rust_player_learning as local
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, learner_for

    current = learner_for()
    with pytest.raises(ContractError, match="HostAdmission"):
        local.LocalGameLearner(current.model, 17, replace(current.binding, device="cuda:0"),
            RESUME, actions=ACTIONS, rules=RULES)


def test_local_hpo_saved_snapshot_restores_without_actor9_metadata(tmp_path, monkeypatch):
    import json

    import torch

    from gf_training import rust_player_learning as local
    from gf_training.hpo_owned_snapshot import OwnedModelSnapshot
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES
    from tests.test_hpo_numeric import learner_for
    from tests.test_hpo_owned_numeric import budget
    from tests.test_structured_learning import assert_same_learners

    current = learner_for()
    account = budget()
    owner = local.LocalHpoLearner(current.model, current.training, 17, current.binding,
        RESUME, actions=ACTIONS, rules=RULES, budget=account)
    monkeypatch.setattr(OwnedModelSnapshot, "actor_metadata",
        property(lambda _self: pytest.fail("local restore constructed actor9 metadata")))
    pair = owner.save(tmp_path / "pair")
    expected_rng = torch.get_rng_state().clone()
    restored = local.LocalHpoLearner(current.model, current.training, 19, current.binding,
        RESUME, actions=ACTIONS, rules=RULES, budget=account)
    restored.restore_snapshot(pair.snapshot,
        resume_manifest=json.loads((pair.directory / "resume.json").read_text()))
    assert_same_learners(current, restored.learner)
    assert torch.equal(expected_rng, torch.get_rng_state())
    pair.snapshot.close()
    assert account.used == 0


@pytest.mark.parametrize("field", ["shuffle_rng", "optimizer_steps"])
def test_fix1_restore_rejects_unbound_saved_metadata_before_any_state_change(tmp_path, field):
    import copy
    import json

    import numpy as np
    import torch

    from gf_training.rust_player_learning import LocalHpoLearner
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES
    from tests.test_hpo_numeric import learner_for
    from tests.test_hpo_owned_numeric import budget

    current = learner_for()
    account = budget()
    owner = LocalHpoLearner(current.model, current.training, 17, current.binding,
        RESUME, actions=ACTIONS, rules=RULES, budget=account)
    pair = owner.save(tmp_path / "pair")
    restored = LocalHpoLearner(current.model, current.training, 19, current.binding,
        RESUME, actions=ACTIONS, rules=RULES, budget=account)
    metadata = json.loads((pair.directory / "resume.json").read_text())
    metadata[field] = (np.random.Generator(np.random.PCG64(123)).bit_generator.state
        if field == "shuffle_rng" else 1)
    learner = restored.learner
    weights = {name: value.clone() for name, value in learner.network.state_dict().items()}
    optimizer = copy.deepcopy(learner.optimizer.state_dict())
    shuffle = copy.deepcopy(learner.shuffle.bit_generator.state)
    rng = torch.get_rng_state().clone()
    identity = (learner.network, learner.optimizer, learner.shuffle,
        learner.steps, learner._owned_generation, learner._owned_snapshot, learner._owned_source_budget)
    with pytest.raises(ContractError, match="saved resume"):
        restored.restore_snapshot(pair.snapshot, resume_manifest=metadata)
    assert identity == (learner.network, learner.optimizer, learner.shuffle,
        learner.steps, learner._owned_generation, learner._owned_snapshot, learner._owned_source_budget)
    assert learner.optimizer.state_dict() == optimizer
    assert canonical(learner.shuffle.bit_generator.state) == canonical(shuffle)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(weights[name], value) for name, value in learner.network.state_dict().items())
    pair.snapshot.close()


def test_local_hpo_same_synthetic_numeric_update_and_saved_adam(tmp_path, monkeypatch):
    """Numerical control only: the fixture is historical capture, never new Source."""
    import json

    import torch

    from gf_training import rust_player_learning as local
    from gf_training.hpo_collection import selection_for_counts
    from gf_training.hpo_owned_rollout import encode_owned_batch
    from gf_training.hpo_rollout import HpoRollout
    from tests import test_hpo_owned_numeric as fixtures
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES
    from tests.test_hpo_numeric import learner_for
    from tests.test_structured_learning import assert_same_learners

    reference = learner_for()
    account = fixtures.budget()
    owner = local.LocalHpoLearner(reference.model, reference.training, 17, reference.binding,
        RESUME, actions=ACTIONS, rules=RULES, budget=account)
    monkeypatch.setattr(fixtures, "budget", lambda: account)
    captured, issuer, plan, frozen, _, records = fixtures.captured_record(owner.learner)
    selection = selection_for_counts((3,), learning_seed=17, batch=0,
        decision_budget=3, used_before=0)
    numeric = encode_owned_batch(captured, owner=issuer, plan=plan, snapshot_owner=frozen,
        model=reference.model, training=reference.training, actions=ACTIONS, rules=RULES,
        selected_locations=((0, 0), (0, 1), (0, 2)), selection=selection, budget=account)
    numeric.persist(tmp_path / "numeric")
    strict = HpoRollout((records,), reference.model, reference.training, actions=ACTIONS,
        rules=RULES, selected_locations=((0, 0), (0, 1), (0, 2)))
    reference.update(strict)
    expected_rng = torch.get_rng_state().clone()
    owner.update_owned(numeric)
    assert_same_learners(reference, owner.learner)
    assert torch.equal(expected_rng, torch.get_rng_state())
    with pytest.raises(ContractError, match="single use"):
        owner.learner.update_owned(numeric)
    pair = owner.save(tmp_path / "pair")
    restored = local.LocalHpoLearner(reference.model, reference.training, 19, reference.binding,
        RESUME, actions=ACTIONS, rules=RULES, budget=account)
    restored.restore_snapshot(pair.snapshot,
        resume_manifest=json.loads((pair.directory / "resume.json").read_text()))
    assert_same_learners(reference, restored.learner)
    assert torch.equal(expected_rng, torch.get_rng_state())
    numeric.close()
    captured.close()
    frozen.close()
    pair.snapshot.close()
    del records, strict, captured, numeric
    assert account.used == 0


def run_cuda_numerical_component(admission, directory):
    """Private actual-supervisor fixture ONLY, under Root's 2GiB/1GiB/120s grant."""
    import gc
    import json
    import os
    from dataclasses import replace

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    from gf_common.group_pack import StorageSettings
    from gf_models.structured_config import InferenceBindingV2
    from gf_training import rust_player_learning as local
    from gf_training.group_pack_resources import StorageBudget
    from gf_training.hpo_collection import selection_for_counts
    from gf_training.hpo_numeric import HpoLearner
    from gf_training.hpo_owned_rollout import encode_owned_batch
    from gf_training.hpo_rollout import HpoRollout
    from gf_training.structured_numeric import GameLearner
    from tests import test_hpo_owned_numeric as fixtures
    from tests.model3_support import model3
    from tests.test_card_instance_learning import ACTIONS, RESUME, RULES, rollout_for
    from tests.test_hpo_network import small_model4
    from tests.test_structured_learning import assert_same_learners

    admission.require()
    assert admission.observation["budget"]["managed_cuda_bytes"] == 2 * 1024**3
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    binding = InferenceBindingV2(device="cuda:0", managed_budget_bytes=2 * 1024**3,
        max_candidates=64, candidate_chunk=2)
    result = {"schema_version": 1, "kind": "rust-player-local-cuda-numerical-component",
        "qualified": False, "source_qualification": "not_performed",
        "actions": asdict(ACTIONS), "rules": asdict(RULES), "pairs": []}

    def rng():
        return torch.get_rng_state().clone(), [state.clone() for state in torch.cuda.get_rng_state_all()]

    def same_rng(expected):
        actual = rng()
        assert torch.equal(expected[0], actual[0])
        assert len(expected[1]) == len(actual[1])
        assert all(torch.equal(a, b) for a, b in zip(expected[1], actual[1], strict=True))

    reference = GameLearner(model3(), 17, binding, RESUME, actions=ACTIONS, rules=RULES)
    owner = local.LocalGameLearner(reference.model, 17, binding, RESUME,
        actions=ACTIONS, rules=RULES, admission=admission)
    rollout = rollout_for(reference)
    reference.update(rollout)
    expected = rng()
    owner.update(rollout)
    assert_same_learners(reference, owner.learner)
    same_rng(expected)
    pair = owner.save(directory / "model3")
    restored = local.LocalGameLearner(reference.model, 19, binding, RESUME,
        actions=ACTIONS, rules=RULES, admission=admission)
    restored.restore(pair.directory)
    assert_same_learners(reference, restored.learner)
    same_rng(expected)
    result["pairs"].append({"model_version": "3", "directory": str(pair.directory),
        "inference_sha256": pair.inference_digest, "resume_sha256": pair.resume_digest})
    del reference, owner, restored, pair, rollout, expected
    gc.collect()

    from gf_training.hpo_config import HPOTrainingConfig
    recipe = replace(HPOTrainingConfig(), epochs=2, minibatch_size=2)
    account = StorageBudget(StorageSettings(budget_bytes=1024**3), admission._control._finish())
    reference = HpoLearner(small_model4(), recipe, 17, binding, RESUME, actions=ACTIONS, rules=RULES)
    owner = local.LocalHpoLearner(reference.model, recipe, 17, binding, RESUME,
        actions=ACTIONS, rules=RULES, budget=account, admission=admission)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fixtures, "budget", lambda: account)
        captured, issuer, plan, frozen, _, records = fixtures.captured_record(owner.learner)
    selection = selection_for_counts((3,), learning_seed=17, batch=0,
        decision_budget=3, used_before=0)
    numeric = encode_owned_batch(captured, owner=issuer, plan=plan, snapshot_owner=frozen,
        model=reference.model, training=recipe, actions=ACTIONS, rules=RULES,
        selected_locations=((0, 0), (0, 1), (0, 2)), selection=selection, budget=account)
    numeric.persist(directory / "numeric-component-only")
    strict = HpoRollout((records,), reference.model, recipe, actions=ACTIONS, rules=RULES,
        selected_locations=((0, 0), (0, 1), (0, 2)))
    reference.update(strict)
    expected = rng()
    owner.update_owned(numeric)
    assert_same_learners(reference, owner.learner)
    same_rng(expected)
    pair = owner.save(directory / "model4")
    restored = local.LocalHpoLearner(reference.model, recipe, 19, binding, RESUME,
        actions=ACTIONS, rules=RULES, budget=account, admission=admission)
    restored.restore_snapshot(pair.snapshot,
        resume_manifest=json.loads((pair.directory / "resume.json").read_text()))
    assert_same_learners(reference, restored.learner)
    same_rng(expected)
    result["pairs"].append({"model_version": "4", "directory": str(pair.directory),
        "inference_sha256": pair.inference_digest, "resume_sha256": pair.resume_digest,
        "training_recipe": asdict(recipe)})
    numeric.close()
    captured.close()
    frozen.close()
    pair.snapshot.close()
    del reference, owner, restored, pair, numeric, captured, frozen, records, strict, expected
    gc.collect()
    assert account.used == 0
    torch.cuda.synchronize()
    result["memory"] = {"source_managed_peak_bytes": account.peak,
        "source_managed_remaining_bytes": account.used,
        "cuda_allocated_bytes": torch.cuda.memory_allocated(),
        "cuda_reserved_bytes": torch.cuda.memory_reserved(),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    assert result["memory"]["cuda_peak_reserved_bytes"] <= 2 * 1024**3
    (directory / "result.json").write_text(canonical(result))


def audit_cuda_saved_pairs_cpu(path):
    """Fresh CPU data inspection forbids importing Torch, initializing/querying CUDA."""
    import importlib.abc
    import json
    import sys
    import time
    from pathlib import Path

    class NoTorch(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "torch" or fullname.startswith("torch."):
                raise AssertionError("cold CPU data audit attempted Torch/CUDA import")

    assert "torch" not in sys.modules
    sys.meta_path.insert(0, NoTorch())
    from gf_common.card_instance import action_config_v3
    from gf_common.card_instance_rules import CardInstanceRules
    from gf_models.arrays import sha256
    from gf_models.structured_artifacts import adam_recipe
    from gf_models.structured_sealed import (
        SealedScan,
        inspect_retained_game_artifact_v3,
        inspect_retained_game_artifact_v4,
    )

    result = json.loads(path.read_text())
    actions, rules = action_config_v3(result["actions"]), CardInstanceRules(**result["rules"])
    for row in result["pairs"]:
        directory = Path(row["directory"])
        assert sha256(directory / "resume.json") == row["resume_sha256"]
        scan = SealedScan(max_owned_bytes=1024**3, deadline=time.monotonic() + 20)
        options = {"expected_inference_digest": row["inference_sha256"],
            "actions": actions, "rules": rules, "scan": scan}
        if row["model_version"] == "4":
            recipe = row["training_recipe"]
            actual = inspect_retained_game_artifact_v4(directory, **options,
                training_recipe=recipe, optimizer_recipe=adam_recipe(recipe["adam_learning_rate"],
                    recipe["adam_beta1"], recipe["adam_beta2"], recipe["adam_epsilon"]))
        else:
            actual = inspect_retained_game_artifact_v3(directory, **options)
        assert actual.resume["binding"]["device"] == "cuda:0"
        assert actual.resume["cuda_rng_count"] >= 1
        assert actual.resume["optimizer_steps"] > 0
        scan.finalize()
    assert "torch" not in sys.modules
    path.with_name("cpu-data-audit.json").write_text(canonical({
        "kind": "rust-player-cuda-saved-state-component-audit", "qualified": False,
        "pairs": 2, "torch_imported": False, "source_qualification": "not_performed"}))
