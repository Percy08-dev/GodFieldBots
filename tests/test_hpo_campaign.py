"""Actual durable controller/Optuna state with external execution I/O isolated.

These synthetic receipts cannot qualify a learning/evaluation parent; production
verification is independently exercised by the receipt-boundary negative tests.
"""
import asyncio
from types import SimpleNamespace

import pytest

from gf_cli.hpo_config import campaign_config
from gf_cli.hpo_storage import CampaignStore
from tests.test_hpo_config import campaign_raw


@pytest.mark.parametrize('model_id', ['gru', 'transformer'])
@pytest.mark.parametrize(('case', 'games'), [('pair', 4), ('mixed', 8)])
def test_v2_sequence_campaign_preflight_and_control_keep_the_declared_batch(tmp_path, model_id, case, games):
    from gf_cli.hpo import validate
    from gf_cli.hpo_campaign import campaign_requests
    from gf_cli.hpo_config import load_hpo_config, materialize_hpo_run
    from tools.hpo_selfplay_smoke import materialize

    loaded = load_hpo_config(materialize(model_id, case, tmp_path / 'campaign'))
    preview = validate(loaded, storage_probe=False)
    _slot, kind, control = campaign_requests(loaded.config, ())[0]
    assert kind in ('control', 'outside-control')
    assert preview['canonical_control_identity'] == control.identity
    assert preview['canonical_control_admission'] == preview['resource_admission']
    run = materialize_hpo_run(loaded, control, learning_seed=17, run_id='00000000-0000-0000-0000-000000000017')
    assert run.config.model.model_id == model_id
    assert control.model == loaded.config.model
    assert run.effective['hpo_spec']['training_recipe']['collection_games'] == games
    assert run.effective['hpo_spec']['training_recipe']['version'] == 'hpo-ppo-v2'
    assert run.effective['hpo_spec']['encoder'] == 'canonical-python'


def test_v1_model4_control_keeps_the_historical_defaults(tmp_path):
    from gf_cli.hpo_campaign import canonical_control
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
    from gf_models.hpo_config import model_defaults_v4
    from gf_training.hpo_config import HPOTrainingConfig, effective_settings

    loaded = campaign_config(campaign_raw() | {'training': {'epochs': 2}}, origin=tmp_path)
    expected = effective_settings(model_defaults_v4('mlp'), HPOTrainingConfig(), {},
        layout=CORRECTED_CARD_INSTANCE_LAYOUT)
    assert canonical_control(loaded.config) == expected
    assert loaded.config.training.epochs == 2 and expected.training.epochs == 4


def controller_fixture(tmp_path,monkeypatch,*,owned=False):
    import gf_cli.hpo as cli
    import gf_cli.hpo_evaluation as evaluation
    raw = campaign_raw()
    raw.update(trial_count=1,session_seconds=5)
    raw["space"] = {"parameters":[{"path":"training.epochs","kind":"categorical","choices":[2,4]}],"coupled":[]}
    raw["storage"] = {"parent_root":str(tmp_path),"numeric_root":str(tmp_path),"optuna_path":str(tmp_path / "study.sqlite3")}
    if owned:
        raw.update(schema_version=4,origin='producer-owned-v1',encoder='canonical-python',runtime={'mode':'resident-worker-v1','cache_entries':6,'cache_weight_bytes':134217728})
    loaded = campaign_config(raw,origin=tmp_path)
    clock = [0.]
    import time
    monkeypatch.setattr(cli,"time",SimpleNamespace(monotonic=lambda:clock[0],time=time.time))
    monkeypatch.setattr(cli,"check_storage",lambda *args,**kwargs: {"scope":"unqualified storage unit"})
    monkeypatch.setattr(cli,"_conditions",lambda loaded:{"scope":"unqualified controller unit"})
    calls = []
    async def train(store,loaded,campaign,proposal,seed,**kwargs):
        calls.append(("train",seed))
        folder = f"proposals/{proposal.number:06}/seeds/{seed}"
        store.put(folder+"/training.intent.json",{"scope":"unqualified"})
        store.put(folder+"/training.json",{"training_seed":seed,"used_decisions":loaded.config.decision_budget,"generation":3,"scope":"unqualified"})
        clock[0] += 6
    async def evaluate(store,loaded,campaign,proposal,training,*,output,**kwargs):
        seed=training["training_seed"]
        calls.append(("evaluate",seed))
        folder=f"proposals/{proposal.number:06}/seeds/{seed}"
        store.put(folder+"/evaluation.intent.json",{"scope":"unqualified"})
        store.put(folder+"/evaluation.json",{"scope":"unqualified"})
        clock[0] += 6
    monkeypatch.setattr(cli,"_train_seed",train)
    monkeypatch.setattr(cli,"evaluate_seed",evaluate)
    monkeypatch.setattr(cli,"verify_training_receipt",lambda store,loaded,campaign,proposal,seed,**kwargs:
        store.get(f"proposals/{proposal.number:06}/seeds/{seed}/training.json")[0])
    monkeypatch.setattr(cli,"verify_seed_evaluation",lambda *args,**kwargs: None)
    def aggregate(store,loaded,campaign,proposal,**kwargs):
        return {"schema_version":1,"kind":"hpo-evaluation","proposal_sha256":proposal.sha256,
            "training_receipts":[],"evaluation_receipts":[],"value":.5,"projection_sha256":"a"*64,
            "label":"exploratory-hpo-validation"}
    monkeypatch.setattr(cli,"aggregate_trial_evaluation",aggregate)
    def verify(store,loaded,campaign,proposal,**kwargs):
        value,sha=store.get(f"proposals/{proposal.number:06}/evaluation.json")
        return value,value["value"],sha
    monkeypatch.setattr(evaluation,"verify_trial_evaluation",verify)
    return cli,loaded,clock,calls


def test_session_overrun_finishes_whole_operations_and_resume_never_retrains_closed_seeds(tmp_path,monkeypatch):
    cli,loaded,_,calls=controller_fixture(tmp_path,monkeypatch)
    directory=tmp_path / "campaign"
    first=asyncio.run(cli.run_campaign(loaded,directory,mode="fresh"))
    assert first["status"]=="paused"
    assert calls==[("train",17)]
    for _ in range(4): result=asyncio.run(cli.run_campaign(loaded,directory,mode="resume"))
    assert result["status"]=="complete"
    assert calls==[("train",17),("evaluate",17),("train",29),("evaluate",29)]
    with CampaignStore(directory,mode="resume",max_owned_bytes=loaded.config.operating.parent_budget_bytes) as store:
        value,_=store.get("proposals/000000/tell.receipt.json")
        assert value["state"]=="COMPLETE" and value["value"]==.5


def test_live_validation_intent_does_not_claim_an_optuna_trial(tmp_path, monkeypatch):
    cli, loaded, _, calls = controller_fixture(tmp_path, monkeypatch)
    directory = tmp_path / "campaign"
    asyncio.run(cli.run_campaign(loaded, directory, mode="fresh"))
    with CampaignStore(directory, mode="resume", max_owned_bytes=loaded.config.operating.parent_budget_bytes) as store:
        store.put("proposals/000000/seeds/17/live-validations/0/intent.json",
                  {"schema_version": 2, "kind": "hpo-live-validation-intent-v2"})
    for _ in range(4):
        result = asyncio.run(cli.run_campaign(loaded, directory, mode="resume"))
    assert result["status"] == "complete"
    assert calls == [("train", 17), ("evaluate", 17), ("train", 29), ("evaluate", 29)]


def test_after_cleanup_before_closed_receipt_gap_fails_whole_trial_without_retry(tmp_path,monkeypatch):
    cli,loaded,_,calls=controller_fixture(tmp_path,monkeypatch)
    directory=tmp_path / "campaign"
    asyncio.run(cli.run_campaign(loaded,directory,mode="fresh"))
    # Controlled external cleanup may have finished, but an absent closed
    # receipt is deliberately NOT reconstructed from success-looking data.
    (directory / "proposals/000000/seeds/17/training.json").unlink()
    result=asyncio.run(cli.run_campaign(loaded,directory,mode="resume"))
    assert result["failed_in_session"]==1
    assert calls==[("train",17)]
    with CampaignStore(directory,mode="resume",max_owned_bytes=loaded.config.operating.parent_budget_bytes) as store:
        value,_=store.get("proposals/000000/tell.receipt.json")
        assert value["state"]=="FAIL" and value["value"] is None


def test_stage_settings_are_fresh_only_and_failures_override_success_looking_data(tmp_path,monkeypatch):
    cli,loaded,_,_=controller_fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError):
        asyncio.run(cli.run_campaign(loaded,tmp_path / "campaign",mode="resume",seed_paths=(tmp_path / "seed",)))


def test_closed_prior_seed_is_revalidated_before_later_seed_executes(tmp_path,monkeypatch):
    cli,loaded,_,calls=controller_fixture(tmp_path,monkeypatch)
    directory=tmp_path / "campaign"
    asyncio.run(cli.run_campaign(loaded,directory,mode="fresh"))
    asyncio.run(cli.run_campaign(loaded,directory,mode="resume"))
    checked=[]
    monkeypatch.setattr(cli,"verify_seed_evaluation",lambda *args,**kwargs: checked.append(args[4]))
    original=cli._train_seed
    async def later_seed(*args,**kwargs):
        if args[4]==29:
            assert 17 in checked,"closed prior seed must be independently revalidated before reuse"
        await original(*args,**kwargs)
    monkeypatch.setattr(cli,"_train_seed",later_seed)
    result=asyncio.run(cli.run_campaign(loaded,directory,mode="resume"))
    assert result["status"]=="paused"
    assert ("train",29) in calls


def test_recorded_failure_wins_over_success_looking_seed_receipts(tmp_path,monkeypatch):
    cli,loaded,_,calls=controller_fixture(tmp_path,monkeypatch)
    directory=tmp_path / "campaign"
    asyncio.run(cli.run_campaign(loaded,directory,mode="fresh"))
    with CampaignStore(directory,mode="resume",max_owned_bytes=loaded.config.operating.parent_budget_bytes) as store:
        store.put("proposals/000000/failure.json",{"schema_version":1,"kind":"hpo-proposal-failure","reason":"recorded-failure"})
        store.put("proposals/000000/seeds/17/evaluation.json",{"scope":"success-looking unqualified"})
    result=asyncio.run(cli.run_campaign(loaded,directory,mode="resume"))
    assert result["failed_in_session"]==1
    assert calls==[("train",17)]


def test_outside_control_progress_counts_are_separate_from_in_space_trials(tmp_path,monkeypatch):
    from dataclasses import asdict, replace

    from gf_cli.hpo_progress import read_progress
    from gf_common.domain import digest
    from gf_training.hpo_config import search_space
    cli,loaded,_,calls=controller_fixture(tmp_path,monkeypatch)
    # Canonical epochs=4 cannot be encoded in this one-slot epochs=2 study.
    loaded=replace(loaded,config=replace(loaded.config,space=search_space({'parameters':[
        {'path':'training.epochs','kind':'fixed','value':2}],'coupled':[]},model_id='mlp')))
    raw=asdict(loaded.config)
    loaded=replace(loaded,effective=raw,sha256=digest({'campaign':raw,'base':loaded.base.sha256}))
    directory=tmp_path/'campaign'
    result=asyncio.run(cli.run_campaign(loaded,directory,mode='fresh',progress='off'))
    snapshot=read_progress(directory)['snapshot']
    assert result['status']=='paused' and calls==[('train',17)]
    assert snapshot['proposal_kind']=='outside-control'
    assert snapshot['outside_control_count']==1 and snapshot['attempted_trial_count']==0
    assert snapshot['declared_trial_count']==1 and snapshot['model']=='mlp' and snapshot['seed']==17
    assert snapshot['status']=='session-boundary'


def test_evaluation_progress_uses_verified_committed_training_counts(tmp_path,monkeypatch):
    from gf_cli.hpo_progress import read_progress
    cli,loaded,_,_=controller_fixture(tmp_path,monkeypatch)
    directory=tmp_path/'campaign'
    asyncio.run(cli.run_campaign(loaded,directory,mode='fresh',progress='off'))
    asyncio.run(cli.run_campaign(loaded,directory,mode='resume',progress='off'))
    snapshot=read_progress(directory)['snapshot']
    assert snapshot['committed_used']==loaded.config.decision_budget
    assert snapshot['committed_updates']==3
    assert snapshot['seed']==17 and snapshot['status']=='session-boundary'


def test_campaign_execution_survives_optional_heartbeat_factory_failure(tmp_path,monkeypatch):
    cli,loaded,_,calls=controller_fixture(tmp_path,monkeypatch)
    async def run():
        loop=asyncio.get_running_loop()
        original=loop.get_task_factory()
        def factory(loop,coroutine,**options):
            if coroutine.cr_code.co_name=='heartbeat':
                raise RuntimeError('optional heartbeat creation failure')
            return asyncio.Task(coroutine,loop=loop,**options)
        loop.set_task_factory(factory)
        try:
            return await cli.run_campaign(loaded,tmp_path/'campaign',mode='fresh',progress='off')
        finally:
            loop.set_task_factory(original)
    result=asyncio.run(run())
    assert result['status']=='paused' and calls==[('train',17)]


def test_owned_campaign_preserves_session_boundary_and_external_receipt_reuse(tmp_path,monkeypatch):
    cli,loaded,_,calls=controller_fixture(tmp_path,monkeypatch,owned=True)
    directory=tmp_path/'campaign'
    first=asyncio.run(cli.run_campaign(loaded,directory,mode='fresh'))
    assert first['status']=='paused' and calls==[('train',17)]
    for _ in range(4): result=asyncio.run(cli.run_campaign(loaded,directory,mode='resume'))
    assert result['status']=='complete'
    assert calls==[('train',17),('evaluate',17),('train',29),('evaluate',29)]
