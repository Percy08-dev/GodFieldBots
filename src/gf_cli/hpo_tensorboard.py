"""Optional loopback TensorBoard companion for the interactive HPO watcher."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from gf_cli.hpo_progress_records import StandaloneScalarHistory
from gf_common.domain import Json, integer
from gf_common.hpo_progress import finite_number

_STARTING = 'TensorBoard: starting'
_OVERVIEW_FILE = 'overview.json'
_OVERVIEW_TAG = 'HPO watch'
_OVERVIEW_BYTES = 8192  # The snapshot contains only the four bounded display groups.
_OVERVIEW_UNAVAILABLE = '<p>HPO watch overview unavailable.</p>'


class TensorBoardWatch:
    """Own the optional process, its liveness pipe and private event workspace."""

    def __init__(self, root: Path, *, interval: float) -> None:
        self._workspace: tempfile.TemporaryDirectory[str] | None = None
        self._child: subprocess.Popen[bytes] | None = None
        self._startup = _STARTING
        self._overview: tuple[int | None, str] | None = None
        if importlib.util.find_spec('tensorboard') is None:
            self._startup = 'TensorBoard: optional extra tensorboard is not installed'
            return
        # An inherited TMPDIR may point at the observed run. The directory
        # for derived events must always be outside the read-only parent.
        temp_root = Path('/tmp')
        if temp_root.is_relative_to(root.absolute()):
            self._startup = 'TensorBoard: temporary workspace unavailable outside the run'
            return
        try:
            self._workspace = tempfile.TemporaryDirectory(prefix='gf-hpo-tb-', dir=temp_root)
            self._child = subprocess.Popen(
                [sys.executable, '-m', 'gf_cli.hpo_tensorboard', '--path', str(root.absolute()),
                 '--work-dir', self._workspace.name, '--interval', str(interval)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
            )
        except OSError:
            self._startup = 'TensorBoard: companion could not start'
            self.close()

    def line(self) -> str:
        if self._child is None or self._workspace is None:
            return self._startup
        exit_code = self._child.poll()
        if exit_code is not None:
            return f'TensorBoard: companion stopped (exit {exit_code})'
        try:
            text = (Path(self._workspace.name) / 'status').read_text(encoding='ascii')
        except FileNotFoundError:
            return _STARTING
        except (OSError, UnicodeError):
            return 'TensorBoard: companion status unavailable'
        port, _, status = text.partition(' ')
        if not port.isdecimal() or len(port) > 5 or not 0 < int(port) <= 65535:
            return 'TensorBoard: companion status unavailable'
        line = f'TensorBoard: http://127.0.0.1:{port}/'
        if status == 'waiting':
            line += ' (waiting for consistent committed records)'
        return line

    def publish_overview(self, overview: tuple[int | None, str] | None) -> None:
        if (self._workspace is None or self._child is None or self._child.poll() is not None
                or self._overview == overview):
            return
        snapshot = Path(self._workspace.name) / _OVERVIEW_FILE
        try:
            if overview is None:
                snapshot.unlink(missing_ok=True)
            else:
                step, markdown = overview
                raw = json.dumps({'wall_time': time.time(), 'step': step,
                                  'markdown': markdown}).encode('ascii')
                if len(raw) > _OVERVIEW_BYTES:
                    raise ValueError('oversized overview snapshot')
                pending = snapshot.with_suffix('.next')
                pending.write_bytes(raw)
                pending.replace(snapshot)
        except (OSError, ValueError):
            with contextlib.suppress(OSError):
                snapshot.unlink(missing_ok=True)
                self._overview = None
        else:
            self._overview = overview

    def close(self) -> None:
        child, self._child = self._child, None
        workspace, self._workspace = self._workspace, None
        if child is not None:
            assert child.stdin is not None
            child.stdin.close()
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        if workspace is not None:
            workspace.cleanup()


def _write_overview(work_dir: Path, overview: tuple[int | None, str] | None) -> tuple[int | None, str] | None:
    snapshot = work_dir / _OVERVIEW_FILE
    try:
        if overview is None:
            snapshot.unlink(missing_ok=True)
        else:
            step, markdown = overview
            raw = json.dumps({'wall_time': time.time(), 'step': step, 'markdown': markdown}).encode('ascii')
            if len(raw) > _OVERVIEW_BYTES:
                raise ValueError('oversized overview snapshot')
            pending = snapshot.with_suffix('.next')
            pending.write_bytes(raw)
            pending.replace(snapshot)
    except (OSError, ValueError):
        with contextlib.suppress(OSError):
            snapshot.unlink(missing_ok=True)
        return None
    return overview


def _status(work_dir: Path, port: int, waiting: bool) -> None:
    pending = work_dir / 'status.next'
    pending.write_text(f'{port} {"waiting" if waiting else "ready"}', encoding='ascii')
    pending.replace(work_dir / 'status')


def _read_overview(work_dir: Path) -> tuple[float, int | None, str]:
    with (work_dir / _OVERVIEW_FILE).open('rb') as source:
        raw = source.read(_OVERVIEW_BYTES + 1)
    if len(raw) > _OVERVIEW_BYTES:
        raise ValueError('oversized overview snapshot')
    snapshot = json.loads(raw)
    wall_time, step, markdown = snapshot['wall_time'], snapshot['step'], snapshot['markdown']
    if not finite_number(wall_time) or type(markdown) is not str:
        raise ValueError('invalid overview snapshot')
    return wall_time, None if step is None else integer(step), markdown


def _overview_plugins(work_dir: Path) -> list[Any]:
    default = importlib.import_module('tensorboard.default')
    base = importlib.import_module('tensorboard.plugins.base_plugin')
    plugin_util = importlib.import_module('tensorboard.plugin_util')
    text_plugin = importlib.import_module('tensorboard.plugins.text.text_plugin')

    class Overview(text_plugin.TextPlugin):  # type: ignore[name-defined]
        def is_active(self) -> bool:
            return True

        def frontend_metadata(self) -> Any:
            return base.FrontendMetadata(element_name='tf-text-dashboard', tab_name='Overview')

        def index_impl(self, ctx: Any, experiment: str) -> dict[str, list[str]]:
            return {'.': [_OVERVIEW_TAG]}

        def text_impl(self, ctx: Any, run: str, tag: str, experiment: str,
                      enable_markdown: bool) -> list[Json]:
            if (run, tag) != ('.', _OVERVIEW_TAG):
                return []
            wall_time = 0.
            step: int | None = None
            try:
                wall_time, step, markdown = _read_overview(work_dir)
                render = plugin_util.markdown_to_safe_html if enable_markdown else plugin_util.safe_html
                html = render(markdown)
            except Exception:  # noqa: BLE001 - isolate optional snapshot and renderer failures
                html = _OVERVIEW_UNAVAILABLE
                if step is None:
                    html += '<p>Step 0 is an unconfirmed placeholder.</p>'
            return [{'wall_time': wall_time, 'step': 0 if step is None else step, 'text': html}]

    return [Overview if plugin is text_plugin.TextPlugin else plugin for plugin in default.get_plugins()]


def _worker(root: Path, work_dir: Path, interval: float) -> None:
    from gf_cli.hpo_campaign_progress import CampaignScalarHistory, read_native_campaign
    from gf_cli.hpo_progress import read_progress

    program = importlib.import_module('tensorboard.program')
    event_pb2 = importlib.import_module('tensorboard.compat.proto.event_pb2')
    summary_pb2 = importlib.import_module('tensorboard.compat.proto.summary_pb2')
    tensor_pb2 = importlib.import_module('tensorboard.compat.proto.tensor_pb2')
    types_pb2 = importlib.import_module('tensorboard.compat.proto.types_pb2')
    writer_module = importlib.import_module('tensorboard.summary.writer.event_file_writer')

    logdir = work_dir / 'events'
    board = program.TensorBoard(plugins=_overview_plugins(work_dir))
    board.configure(['tensorboard', '--host=127.0.0.1', '--port=0', '--load_fast=false',
                     '--logdir', str(logdir), '--reload_interval', str(interval)])
    manifest = read_native_campaign(root)
    campaign = CampaignScalarHistory(root, manifest) if manifest is not None else None
    standalone = None if campaign is not None else StandaloneScalarHistory(root)
    writer = writer_module.EventFileWriter(str(logdir)) if standalone is not None else None
    writer_label = '.'
    previous_overview = None
    try:
        port = urlsplit(board.launch()).port
        assert port is not None
        metadata = summary_pb2.SummaryMetadata(
            plugin_data=summary_pb2.SummaryMetadata.PluginData(plugin_name='scalars'),
            data_class=summary_pb2.DATA_CLASS_SCALAR,
        )
        previous_waiting = None
        while not select.select([sys.stdin], [], [], 0)[0]:
            label = '.'
            if campaign is None:
                assert standalone is not None
                rows = standalone.poll()
                waiting = rows is None
            else:
                observation = campaign.poll(read_progress(root))
                rows = observation.rows
                waiting = observation.step is None
                overview = observation.step, observation.markdown
                if overview != previous_overview:
                    previous_overview = _write_overview(work_dir, overview)
                if observation.parent is not None:
                    label = observation.parent.label
            if select.select([sys.stdin], [], [], 0)[0]:
                break
            if writer is not None and writer_label != label:
                writer.close()
                writer = None
            if rows:
                if writer is None:
                    writer = writer_module.EventFileWriter(str(logdir / label))
                    writer_label = label
                observed = time.time()
                for row in rows:
                    summary = summary_pb2.Summary(value=[
                        summary_pb2.Summary.Value(
                            tag=tag, metadata=metadata, tensor=tensor_pb2.TensorProto(
                                dtype=types_pb2.DT_DOUBLE, double_val=[value]),
                        ) for tag, value in row.values.items()
                    ])
                    writer.add_event(event_pb2.Event(
                        wall_time=observed, step=row.step, summary=summary))
                # No retry after a write or flush failure, which might have
                # published a prefix to this event stream.
                writer.flush()
            if waiting != previous_waiting:
                _status(work_dir, port, waiting)
                previous_waiting = waiting
            if select.select([sys.stdin], [], [], interval)[0]:
                break
    finally:
        if writer is not None:
            writer.close()


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--interval', type=float, required=True)
    args = parser.parse_args()
    _worker(args.path, args.work_dir, args.interval)


if __name__ == '__main__':
    _main()
