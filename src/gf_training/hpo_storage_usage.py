"""Private, read-only storage observations for the Native HPO coordinator."""
from __future__ import annotations

import errno
import os
import stat
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Protocol

from gf_common.domain import ContractError

type _Identity = tuple[int, int]


class _ReferenceWalk(Protocol):
    def __call__(self, directory: Path, deadline: float, /, *,
                 external_roots: tuple[Path, ...]) -> int: ...


def _matches_directory(info: os.stat_result, identity: _Identity) -> bool:
    return stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == identity


@dataclass(slots=True)
class _Directory:
    parent_fd: int | None
    name: str
    fd: int
    identity: _Identity

    def verify_name(self) -> None:
        try:
            info = os.stat(self.name, dir_fd=self.parent_fd, follow_symlinks=False)
        except (FileNotFoundError, NotADirectoryError) as error:
            raise ContractError('owned PPO storage directory changed during measurement') from error
        if not _matches_directory(info, self.identity):
            raise ContractError('owned PPO storage directory changed during measurement')


def _open_directory(parent_fd: int, name: str, identity: _Identity, access: int) -> _Directory:
    try:
        fd = os.open(name, access | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise ContractError('owned PPO storage directory changed before open') from error
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ContractError('symlink in owned PPO storage') from error
        raise
    try:
        if not _matches_directory(os.fstat(fd), identity):
            raise ContractError('owned PPO storage directory changed before enumeration')
        return _Directory(parent_fd, name, fd, identity)
    except BaseException:
        os.close(fd)
        raise


def _measure_tree(parent_fd: int, name: str, seen: set[_Identity], deadline: float) -> int:
    total = 0
    frames: list[tuple[_Directory, list[str]]] = []
    try:
        while True:
            if monotonic() >= deadline:
                raise TimeoutError('owned storage measurement deadline')
            try:
                info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                mode = info.st_mode
                if stat.S_ISLNK(mode):
                    raise ContractError('symlink in owned PPO storage')
                identity = (info.st_dev, info.st_ino)
                if identity not in seen:
                    seen.add(identity)
                    if stat.S_ISREG(mode):
                        total += info.st_size
                    elif stat.S_ISDIR(mode):
                        opened = _open_directory(parent_fd, name, identity, os.O_RDONLY)
                        try:
                            with os.scandir(opened.fd) as entries:
                                children = [entry.name for entry in entries]
                            opened.verify_name()
                            frames.append((opened, children))
                        except BaseException:
                            os.close(opened.fd)
                            raise
                    else:
                        raise ContractError('nonregular owned PPO storage entry')

            while frames and not frames[-1][1]:
                opened = frames[-1][0]
                opened.verify_name()
                frames.pop()
                os.close(opened.fd)
            if not frames:
                return total
            opened, children = frames[-1]
            parent_fd, name = opened.fd, children.pop()
    finally:
        with ExitStack() as remaining:
            for opened, _ in frames:
                remaining.callback(os.close, opened.fd)


def _measure_root(root: Path, seen: set[_Identity], deadline: float) -> int:
    ancestry: list[_Directory] = []
    total = 0
    with ExitStack() as held:
        parent_fd = os.open(root.anchor, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
        held.callback(os.close, parent_fd)
        anchor_info = os.fstat(parent_fd)
        ancestry.append(_Directory(None, root.anchor, parent_fd,
                                   (anchor_info.st_dev, anchor_info.st_ino)))
        for name in root.parts[1:-1]:
            try:
                info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                break
            if stat.S_ISLNK(info.st_mode):
                raise ContractError('symlink in owned PPO storage')
            if not stat.S_ISDIR(info.st_mode):
                raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), root)
            opened = _open_directory(parent_fd, name, (info.st_dev, info.st_ino), os.O_PATH)
            held.callback(os.close, opened.fd)
            ancestry.append(opened)
            parent_fd = opened.fd
        else:
            total = _measure_tree(parent_fd, root.name or '.', seen, deadline)
        for opened in reversed(ancestry):
            opened.verify_name()
    return total


def native_hpo_owned_bytes(directory: Path, deadline: float, *, external_roots: tuple[Path, ...] = (),
                           reference: _ReferenceWalk) -> int:
    """Observe the same roots and byte metric as the reference PPO walk."""
    roots = (directory, *external_roots)
    if sys.platform == 'linux' and all('..' not in path.parts for path in roots):
        seen: set[_Identity] = set()
        total = 0
        try:
            for path in reversed(roots):
                if monotonic() >= deadline:
                    raise TimeoutError('owned storage measurement deadline')
                total += _measure_root(path.absolute(), seen, deadline)
            if monotonic() >= deadline:
                raise TimeoutError('owned storage measurement deadline')
        except OSError as error:
            if error.errno not in (errno.EMFILE, errno.ENFILE):
                raise
        else:
            return total
    # Re-enter the unchanged walk only after all descriptor owners have exited.
    return reference(directory, deadline, external_roots=external_roots)
