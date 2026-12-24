#!/usr/bin/env python3
"""Zero-Copy C-ABI Batch Tensor Bridge for `unigame-vm v1.0.0` (`|V| = 1024`).

Directly shares contiguous `ctypes` / `NumPy` / `PyTorch` (`torch.frombuffer`) memory
with `libunigame_vm` (`rayon` multi-core parallel rollouts & FOSG tokenization):
  - `obs_tokens`:    `uint16 [B, max_seq_len]` in `0..1024`
  - `obs_lens`:      `uint16 [B]`
  - `action_tokens`: `uint16 [B, max_actions, 16]` in `0..1024`
  - `legal_mask`:    `uint8  [B, max_actions]` (`1` = legal, `0` = pad)
  - `num_legal`:     `uint16 [B]`
  - `current_seat`:  `uint8  [B]`
  - `rewards`:       `float32 [B, 10]` (zero-sum terminal `net_delta`)
  - `dones`:         `uint8  [B]`
  - `winning_group`: `int8   [B]`
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from ctypes import POINTER, c_bool, c_float, c_int8, c_size_t, c_uint8, c_uint16, c_uint64, c_void_p
import os
from pathlib import Path
import sys
from typing import Optional

VOCAB_SIZE = 1024
MAX_SEATS = 10
ACTION_TOKEN_STRIDE = 16


def _locate_cdylib(explicit_path: Optional[str | Path] = None) -> Path:
    if explicit_path is not None:
        p = Path(explicit_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"libunigame_vm not found at {p}")

    vm_dir = Path(__file__).resolve().parent.parent
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if os.name == "nt" else ".so")
    prefix = "" if os.name == "nt" else "lib"
    lib_name = f"{prefix}unigame_vm{ext}"

    candidates = [
        vm_dir / "target" / "release" / lib_name,
        vm_dir / "target" / "debug" / lib_name,
    ]
    cargo_target_env = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target_env:
        candidates.insert(0, Path(cargo_target_env) / "release" / lib_name)

    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "targets"
    if cargo_home.is_dir():
        for sub in sorted(cargo_home.glob("unigame-vm-*/release/" + lib_name)):
            candidates.insert(0, sub)

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate {lib_name}; run `cargo build --release --lib` first.")


class UniGameLib:
    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        self.path = _locate_cdylib(lib_path)
        lib = ctypes.CDLL(str(self.path))

        lib.unigame_rule_compile_file.argtypes = [POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t]
        lib.unigame_rule_compile_file.restype = c_void_p

        lib.unigame_rule_compile_source.argtypes = [
            POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t
        ]
        lib.unigame_rule_compile_source.restype = c_void_p

        lib.unigame_rule_num_seats.argtypes = [c_void_p]
        lib.unigame_rule_num_seats.restype = c_uint8

        lib.unigame_rule_probe.argtypes = [c_void_p, POINTER(c_float)]
        lib.unigame_rule_probe.restype = None

        lib.unigame_rule_free.argtypes = [c_void_p]
        lib.unigame_rule_free.restype = None

        lib.unigame_batch_create.argtypes = [c_void_p, c_size_t, c_uint64, c_size_t, c_size_t, c_bool]
        lib.unigame_batch_create.restype = c_void_p

        lib.unigame_batch_reset.argtypes = [c_void_p, c_uint64]
        lib.unigame_batch_reset.restype = None

        lib.unigame_batch_encode.argtypes = [
            c_void_p,
            POINTER(c_uint16),
            POINTER(c_uint16),
            POINTER(c_uint16),
            POINTER(c_uint8),
            POINTER(c_uint16),
            POINTER(c_uint8),
        ]
        lib.unigame_batch_encode.restype = None

        lib.unigame_batch_step.argtypes = [
            c_void_p,
            POINTER(c_uint16),
            c_bool,
            POINTER(c_float),
            POINTER(c_uint8),
            POINTER(c_int8),
        ]
        lib.unigame_batch_step.restype = None

        lib.unigame_batch_free.argtypes = [c_void_p]
        lib.unigame_batch_free.restype = None
        self.lib = lib


class CompiledGameRule:
    def __init__(self, path_or_source: str | Path, *, virtual_name: Optional[str] = None, bridge: Optional[UniGameLib] = None) -> None:
        self.bridge = bridge or UniGameLib()
        err_buf = (c_uint8 * 2048)()
        if virtual_name is None and Path(path_or_source).is_file():
            raw = str(Path(path_or_source).resolve()).encode("utf-8")
            arr = (c_uint8 * len(raw)).from_buffer_copy(raw)
            ptr = self.bridge.lib.unigame_rule_compile_file(arr, len(raw), err_buf, len(err_buf))
        else:
            src_b = str(path_or_source).encode("utf-8")
            nam_b = (virtual_name or "inline_rule.ts").encode("utf-8")
            s_arr = (c_uint8 * len(src_b)).from_buffer_copy(src_b)
            n_arr = (c_uint8 * len(nam_b)).from_buffer_copy(nam_b)
            ptr = self.bridge.lib.unigame_rule_compile_source(s_arr, len(src_b), n_arr, len(nam_b), err_buf, len(err_buf))
        if not ptr:
            msg = bytes(err_buf).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            raise ValueError(f"UniGame rule compilation failed: {msg}")
        self._ptr = c_void_p(ptr)
        self.num_seats = int(self.bridge.lib.unigame_rule_num_seats(self._ptr))
        probe_buf = (c_float * 16)()
        self.bridge.lib.unigame_rule_probe(self._ptr, probe_buf)
        self.rule_probe = tuple(float(x) for x in probe_buf)

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and ptr.value:
            self.bridge.lib.unigame_rule_free(ptr)
            self._ptr = c_void_p(0)


class VectorizedUniGameEnv:
    """Contiguous zero-copy vectorized environment for PyTorch / NumPy self-play & evaluation."""

    def __init__(
        self,
        rule: CompiledGameRule,
        batch_size: int = 64,
        *,
        seed: int = 42,
        max_seq_len: int = 1024,
        max_actions: int = 128,
        permute_symmetry: bool = True,
    ) -> None:
        self.rule = rule
        self.bridge = rule.bridge
        self.batch_size = max(1, int(batch_size))
        self.max_seq_len = max(64, int(max_seq_len))
        self.max_actions = max(2, int(max_actions))

        ptr = self.bridge.lib.unigame_batch_create(
            rule._ptr,
            self.batch_size,
            int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
            self.max_seq_len,
            self.max_actions,
            bool(permute_symmetry),
        )
        if not ptr:
            raise RuntimeError("unigame_batch_create returned null")
        self._ptr = c_void_p(ptr)

        b, l, a = self.batch_size, self.max_seq_len, self.max_actions
        self.obs_tokens_buf = (c_uint16 * (b * l))()
        self.obs_lens_buf = (c_uint16 * b)()
        self.action_tokens_buf = (c_uint16 * (b * a * ACTION_TOKEN_STRIDE))()
        self.legal_mask_buf = (c_uint8 * (b * a))()
        self.num_legal_buf = (c_uint16 * b)()
        self.current_seat_buf = (c_uint8 * b)()
        self.action_indices_buf = (c_uint16 * b)()
        self.rewards_buf = (c_float * (b * MAX_SEATS))()
        self.dones_buf = (c_uint8 * b)()
        self.winning_group_buf = (c_int8 * b)()

    def reset(self, seed: int = 42) -> None:
        self.bridge.lib.unigame_batch_reset(self._ptr, int(seed) & 0xFFFF_FFFF_FFFF_FFFF)

    def encode(self) -> None:
        self.bridge.lib.unigame_batch_encode(
            self._ptr,
            self.obs_tokens_buf,
            self.obs_lens_buf,
            self.action_tokens_buf,
            self.legal_mask_buf,
            self.num_legal_buf,
            self.current_seat_buf,
        )

    def step(self, action_indices: Optional[Sequence[int]] = None, *, auto_reset: bool = True) -> None:
        if action_indices is not None:
            for i in range(self.batch_size):
                self.action_indices_buf[i] = int(action_indices[i])
        self.bridge.lib.unigame_batch_step(
            self._ptr,
            self.action_indices_buf,
            bool(auto_reset),
            self.rewards_buf,
            self.dones_buf,
            self.winning_group_buf,
        )

    def torch_views(self):
        """Returns zero-copy `torch.Tensor` views over the pinned ctypes buffers."""
        import torch

        b, l, a = self.batch_size, self.max_seq_len, self.max_actions
        return {
            "obs_tokens": torch.frombuffer(self.obs_tokens_buf, dtype=torch.uint16).view(b, l),
            "obs_lens": torch.frombuffer(self.obs_lens_buf, dtype=torch.uint16).view(b),
            "action_tokens": torch.frombuffer(self.action_tokens_buf, dtype=torch.uint16).view(b, a, ACTION_TOKEN_STRIDE),
            "legal_mask": torch.frombuffer(self.legal_mask_buf, dtype=torch.uint8).view(b, a),
            "num_legal": torch.frombuffer(self.num_legal_buf, dtype=torch.uint16).view(b),
            "current_seat": torch.frombuffer(self.current_seat_buf, dtype=torch.uint8).view(b),
            "rewards": torch.frombuffer(self.rewards_buf, dtype=torch.float32).view(b, MAX_SEATS),
            "dones": torch.frombuffer(self.dones_buf, dtype=torch.uint8).view(b),
            "winning_group": torch.frombuffer(self.winning_group_buf, dtype=torch.int8).view(b),
        }

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and ptr.value:
            self.bridge.lib.unigame_batch_free(ptr)
            self._ptr = c_void_p(0)


def _run_self_test() -> None:
    vm_dir = Path(__file__).resolve().parent.parent
    bridge = UniGameLib()
    games = sorted((vm_dir / "games").glob("*.ts"))
    assert len(games) == 14, f"Expected 14 games, found {len(games)}"
    for gpath in games:
        rule = CompiledGameRule(gpath, bridge=bridge)
        env = VectorizedUniGameEnv(rule, batch_size=8, seed=20261223, max_seq_len=1024, max_actions=64)
        for step_i in range(24):
            env.encode()
            for i in range(env.batch_size):
                olen = env.obs_lens_buf[i]
                assert 16 <= olen <= env.max_seq_len
                nleg = env.num_legal_buf[i]
                assert nleg >= 1
                env.action_indices_buf[i] = (step_i + i) % nleg
            for tok in env.obs_tokens_buf:
                assert 0 <= tok < VOCAB_SIZE
            for tok in env.action_tokens_buf:
                assert 0 <= tok < VOCAB_SIZE
            env.step(auto_reset=True)
    print(f"[PYTHON_ZERO_COPY_BRIDGE_OK] Verified all {len(games)} games against {bridge.path.name} (|V|={VOCAB_SIZE})")


if __name__ == "__main__":
    from collections.abc import Sequence

    if "--self-test" in sys.argv:
        _run_self_test()
