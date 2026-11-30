"""CPU numeric DATA and real reservations; fixtures grant no Source authority."""
from contextlib import contextmanager

import numpy as np
import pytest

from gf_common.domain import ContractError
from gf_models.pt import rollout_pack_bytes
from tests.neural_pt_support import read_rollout_arrays


@contextmanager
def numeric_data():
    from gf_training.hpo_collection import selection_for_counts
    from gf_training.hpo_owned_rollout import encode_owned_batch
    from tests.test_card_instance_learning import ACTIONS, RULES
    from tests.test_hpo_numeric import learner_for
    from tests.test_hpo_owned_numeric import captured_record
    learner = learner_for()
    batch, owner, plan, snapshot, account, _record = captured_record(learner)
    selection = selection_for_counts((3,), learning_seed=17, batch=0, decision_budget=3, used_before=0)
    numeric = encode_owned_batch(batch, owner=owner, plan=plan, snapshot_owner=snapshot,
        model=learner.model, training=learner.training, actions=ACTIONS, rules=RULES,
        selected_locations=((0, 0), (0, 1), (0, 2)), selection=selection, budget=account)
    try:
        yield numeric, account
    finally:
        numeric.close()
        numeric.require_retired()
        batch.close()
        snapshot.close()


def packing_reservation(numeric):
    layout = [(entry.name, entry.nbytes, len(entry.shape))
        for bank in numeric.banks.banks for entry in bank.descriptors]
    return rollout_pack_bytes(layout) + 32 * len(numeric._metadata_bytes) + 65536


@pytest.mark.parametrize('binding', ['source', 'numeric'])
def test_full_slab_fits_exact_quota_and_keeps_values(tmp_path, binding):
    with numeric_data() as (numeric, account):
        needed = packing_reservation(numeric)
        occupancy = (account.reserve(account.limit - account.used - needed)
            if binding == 'source' else None)
        if binding == 'numeric':
            numeric._numeric_limit = numeric.resident_bytes + needed
        before = account.used
        try:
            output = numeric._persist_within_source_quota(tmp_path/'numeric',
                source_remaining_bytes=account.limit-account.used)
            assert account.used == before
            assert {path.name for path in (tmp_path/'numeric').iterdir()} == {'rollout.pt', 'rollout.json'}
            decoded = read_rollout_arrays(tmp_path/'numeric', output['manifest']['data'])
            assert set(decoded) == set(numeric.banks.names)
            for name, actual in decoded.items():
                np.testing.assert_array_equal(actual, numeric.banks.array(name))
            with pytest.raises(ContractError, match='single use'):
                numeric._persist_within_source_quota(tmp_path/'again', source_remaining_bytes=needed)
        finally:
            if occupancy is not None:
                occupancy.close()


@pytest.mark.parametrize('binding', ['source', 'numeric'])
def test_one_byte_short_refuses_before_array_views_and_persistence(tmp_path, monkeypatch, binding):
    def forbidden(*args, **kwargs):
        pytest.fail('insufficient PT slab admission reached array views')

    with numeric_data() as (numeric, account):
        remaining = packing_reservation(numeric) - 1
        occupancy = (account.reserve(account.limit - account.used - remaining)
            if binding == 'source' else None)
        if binding == 'numeric':
            numeric._numeric_limit = numeric.resident_bytes + remaining
        before = account.used
        monkeypatch.setattr(numeric.banks, 'array', forbidden)
        try:
            with pytest.raises(ContractError, match='persistence'):
                numeric._persist_within_source_quota(tmp_path/'impossible',
                    source_remaining_bytes=account.limit-account.used)
            assert numeric._state == 'FAILED'
            assert account.used == before
            assert not (tmp_path/'impossible').exists()
        finally:
            if occupancy is not None:
                occupancy.close()


def test_competing_source_charge_during_planning_fails_actual_reserve(tmp_path, monkeypatch):
    with numeric_data() as (numeric, account):
        needed = packing_reservation(numeric)
        occupancy = account.reserve(account.limit - account.used - needed)
        competing = []
        original = account.reserve
        def reserve(size):
            competing.append(original(1))
            return original(size)
        monkeypatch.setattr(account, 'reserve', reserve)
        try:
            with pytest.raises(ValueError, match='storage budget exhausted'):
                numeric._persist_within_source_quota(tmp_path/'lost', source_remaining_bytes=needed)
            assert len(competing) == 1
            assert numeric._state == 'FAILED'
            assert not (tmp_path/'lost').exists()
        finally:
            for reservation in competing:
                reservation.close()
            occupancy.close()
