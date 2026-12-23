"""Tests for tether.finetune — the v0.3 MVP surface.

v0.3 scope: SmolVLA LoRA wrapper over lerobot-train + auto-export. These
tests don't actually run lerobot-train (requires GPU + HF dataset
downloads); they mock the subprocess and verify orchestration logic.

Goal: fine-tuning-pipeline (weight 5).
"""
from __future__ import annotations

from pathlib import Path
import json
from unittest.mock import MagicMock, patch

import pytest

from tether.finetune import FinetuneConfig, FinetuneResult, run_finetune
from tether.finetune.run import (
    _build_lerobot_command,
    _locate_checkpoint,
    _validate_config,
)


class TestConfigValidation:
    def test_minimal_valid_config(self, tmp_path):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            base_revision="base-sha",
            dataset="lerobot/libero",
            dataset_revision="dataset-sha",
            output=tmp_path,
        )
        assert _validate_config(cfg) == []

    def test_missing_base_rejected(self, tmp_path):
        cfg = FinetuneConfig(base="", dataset="lerobot/libero", output=tmp_path)
        errs = _validate_config(cfg)
        assert any("base is required" in e for e in errs)

    def test_missing_dataset_rejected(self, tmp_path):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base", dataset="", output=tmp_path
        )
        assert any("dataset is required" in e for e in _validate_config(cfg))

    def test_zero_steps_rejected(self, tmp_path):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            base_revision="base-sha",
            dataset="lerobot/libero",
            dataset_revision="dataset-sha",
            output=tmp_path,
            num_steps=0,
        )
        assert any("num_steps" in e for e in _validate_config(cfg))

    def test_full_mode_rejected_in_v03_for_finetune(self, tmp_path):
        """v0.3 fine-tune supports LoRA only. --mode full is reserved for
        distill (SnapFlow trains full weights). Fine-tune with mode=full
        should fail cleanly."""
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            dataset="lerobot/libero",
            output=tmp_path,
            mode="full",
            phase="train",  # explicit — distill allows full, train does not
            # policy='auto' (default) — from-scratch path NOT triggered
        )
        errs = _validate_config(cfg)
        # Per ADR 2026-05-06: full mode is now allowed for from-scratch
        # training (policy != 'auto'), but still rejected when policy='auto'.
        assert any(
            "supports --mode lora" in e and "from-scratch" in e
            for e in errs
        )

    def test_from_scratch_act_full_mode_accepted(self, tmp_path):
        """ACT-from-scratch (policy='act' + mode='full' + empty base) is allowed
        per ADR 2026-05-06-vendor-auto-soarm.md."""
        cfg = FinetuneConfig(
            base="",  # no pretrained base
            dataset="lerobot/circle_lr",
            output=tmp_path,
            mode="full",
            policy="act",
            chunk_size=31,
            phase="train",
        )
        errs = _validate_config(cfg)
        # No "base required" error + no "mode lora" rejection.
        assert not any("base is required" in e for e in errs)
        assert not any("supports --mode lora" in e for e in errs)

    def test_non_lerobot_backend_rejected(self, tmp_path):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            dataset="lerobot/libero",
            output=tmp_path,
            backend="openpi",
        )
        assert any("v0.3 only supports --backend lerobot" in e for e in _validate_config(cfg))

    def test_bad_precision_rejected(self, tmp_path):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            dataset="lerobot/libero",
            output=tmp_path,
            precision="fp8",
        )
        assert any("precision" in e for e in _validate_config(cfg))

    def test_finetune_non_default_precision_rejected(self, tmp_path):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            dataset="lerobot/libero",
            output=tmp_path,
            precision="fp32",
        )
        errs = _validate_config(cfg)
        assert any("not supported" in e and "precision" in e for e in errs)

    def test_distill_fp32_precision_accepted(self, tmp_path):
        cfg = FinetuneConfig(
            base="",
            dataset="lerobot/libero",
            output=tmp_path,
            mode="full",
            phase="distill",
            teacher_export=str(tmp_path / "teacher"),
            precision="fp32",
        )
        errs = _validate_config(cfg)
        assert not any("precision" in e for e in errs)


class TestLerobotCommandBuild:
    def test_basic_command_shape(self, tmp_path):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            base_revision="base-sha",
            dataset="lerobot/libero",
            dataset_revision="dataset-sha",
            output=tmp_path,
            num_steps=5000,
            batch_size=16,
            learning_rate=2e-4,
            lora_rank=32,
            precision="bf16",
        )
        cmd = _build_lerobot_command(cfg)
        assert cmd[0] == "lerobot-train"
        # Sanity: all the important knobs flow through as draccus args.
        # Schema is pinned to lerobot 0.5.1. If lerobot renames flags
        # upstream, this test catches it.
        joined = " ".join(cmd)
        assert cmd.count("--policy.path=lerobot/smolvla_base") == 1
        assert cmd.count("--policy.input_features=null") == 1
        assert cmd.count("--policy.output_features=null") == 1
        assert "--policy.type=" not in joined
        assert "--policy.pretrained_path=" not in joined
        assert "--policy.pretrained_model_path=" not in joined
        assert "--policy.repo_id=" in joined
        assert "--policy.push_to_hub=false" in joined
        assert "--dataset.repo_id=lerobot/libero" in joined
        assert "--dataset.revision=dataset-sha" in joined
        assert "--steps=5000" in joined
        assert "--batch_size=16" in joined
        assert "--optimizer.lr=0.0002" in joined
        assert "--peft.method_type=lora" in joined
        assert "--peft.r=32" in joined
        # precision is NOT a top-level lerobot 0.5.1 flag — should not appear
        assert "--precision=" not in joined

    def test_policy_type_inference(self):
        from tether.finetune.run import _infer_policy_type

        assert _infer_policy_type("lerobot/smolvla_base") == "smolvla"
        assert _infer_policy_type("lerobot/pi0_base") == "pi0"
        assert _infer_policy_type("lerobot/pi05_base") == "pi05"
        assert _infer_policy_type("nvidia/GR00T-N1.6-3B") == "gr00t_n1_5"

    def test_policy_type_unknown_rejected(self):
        from tether.finetune.run import _infer_policy_type

        with pytest.raises(ValueError, match="Could not infer"):
            _infer_policy_type("some-random/unknown-model")

    def test_from_scratch_selects_type_without_pretrained_path(self, tmp_path):
        cfg = FinetuneConfig(
            base="",
            dataset="lerobot/pusht",
            output=tmp_path,
            mode="full",
            policy="act",
            chunk_size=31,
        )

        cmd = _build_lerobot_command(cfg)
        joined = " ".join(cmd)

        assert cmd.count("--policy.type=act") == 1
        assert "--policy.path=" not in joined
        assert "--policy.input_features=null" not in joined
        assert "--policy.output_features=null" not in joined
        assert "--policy.pretrained_path=" not in joined
        assert "--policy.pretrained_model_path=" not in joined

    @pytest.mark.parametrize(
        "arg_name",
        [
            "policy.path",
            "policy.input_features",
            "policy.output_features",
            "policy.type",
            "policy.pretrained_path",
            "policy.pretrained_model_path",
        ],
    )
    def test_policy_selection_cannot_be_duplicated_by_extra_args(
        self, tmp_path, arg_name
    ):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            dataset="lerobot/libero",
            output=tmp_path,
            extra_lerobot_args={arg_name: "other/value"},
        )

        with pytest.raises(ValueError, match="cannot override policy selection"):
            _build_lerobot_command(cfg)

    def test_extra_args_pass_through(self, tmp_path):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            dataset="lerobot/libero",
            output=tmp_path,
            extra_lerobot_args={"policy.freeze_vision_encoder": "true"},
        )
        cmd = _build_lerobot_command(cfg)
        assert "--policy.freeze_vision_encoder=true" in cmd

    def test_resume_uses_existing_checkpoint_and_lerobot_resume_flag(self, tmp_path):
        (tmp_path / "training" / "checkpoints" / "000010").mkdir(parents=True)
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            dataset="lerobot/libero",
            output=tmp_path,
            resume=True,
        )
        assert _validate_config(cfg) == []
        assert "--resume=true" in _build_lerobot_command(cfg)

    def test_resume_without_checkpoint_is_rejected(self, tmp_path):
        cfg = FinetuneConfig(
            base="lerobot/smolvla_base",
            dataset="lerobot/libero",
            output=tmp_path,
            resume=True,
        )
        assert any("resume requires" in item for item in _validate_config(cfg))


class TestCheckpointLocation:
    def test_missing_dir_returns_none(self, tmp_path):
        assert _locate_checkpoint(tmp_path) is None

    def test_picks_highest_numeric_step(self, tmp_path):
        # Simulate lerobot's checkpoint layout under training/.
        for step in (500, 1000, 1500, 2000):
            d = tmp_path / "training" / "checkpoints" / str(step) / "pretrained_model"
            d.mkdir(parents=True)
            (d / "model.safetensors").write_bytes(b"\x00")
        ckpt = _locate_checkpoint(tmp_path)
        assert ckpt is not None
        assert ckpt.parent.name == "2000"

    def test_legacy_layout_still_works(self, tmp_path):
        """Older layouts (no training/ subdir) are still tolerated."""
        d = tmp_path / "checkpoints" / "1000" / "pretrained_model"
        d.mkdir(parents=True)
        (d / "model.safetensors").write_bytes(b"\x00")
        ckpt = _locate_checkpoint(tmp_path)
        assert ckpt is not None
        assert ckpt.parent.name == "1000"

    def test_falls_back_to_mtime_on_nonnumeric(self, tmp_path):
        (tmp_path / "training" / "checkpoints" / "last").mkdir(parents=True)
        ckpt = _locate_checkpoint(tmp_path)
        assert ckpt is not None


class TestRunFinetuneOrchestration:
    """Mocks subprocess + export to verify the orchestration flow.
    No real training happens — we're testing wiring, not correctness.

    Preflight is auto-skipped in these tests via skip_preflight=True so
    they don't try to hit HF. Preflight is tested separately in
    tests/test_finetune_preflight.py.
    """

    def _setup_fake_checkpoint(self, output_dir: Path, step: int = 1000) -> Path:
        # Match the new layout: tether root / training / checkpoints / <step> / ...
        d = output_dir / "training" / "checkpoints" / str(step) / "pretrained_model"
        d.mkdir(parents=True)
        (d / "model.safetensors").write_bytes(b"\x00")
        return d

    def _cfg(self, tmp_path, **overrides):
        """Build a minimal FinetuneConfig with preflight skipped."""
        defaults = dict(
            base="lerobot/smolvla_base",
            dataset="lerobot/libero",
            output=tmp_path,
            skip_preflight=True,  # isolate orchestration from network
        )
        defaults.update(overrides)
        return FinetuneConfig(**defaults)

    def test_config_failure_aborts(self, tmp_path):
        """Invalid config → aborted status, no subprocess launched."""
        cfg = self._cfg(tmp_path, base="")  # missing base
        with patch("tether.finetune.run._run_lerobot_training") as mock_train:
            result = run_finetune(cfg)
        assert result.status == "aborted"
        mock_train.assert_not_called()
        assert "base is required" in (result.error or "")

    def test_training_failure_surfaces_rc(self, tmp_path):
        cfg = self._cfg(tmp_path)
        with patch("tether.finetune.run._run_lerobot_training", return_value=42):
            result = run_finetune(cfg)
        assert result.status == "training_failed"
        assert "exited with code 42" in (result.error or "")

    def test_successful_training_plus_export(self, tmp_path):
        """Training succeeds (rc=0), checkpoint exists, export mock
        returns ONNX path → FinetuneResult has status=ok + onnx_path."""
        cfg = self._cfg(tmp_path, num_steps=1000)

        def _fake_train(cfg, log_path, **kwargs):
            # Simulate a successful training run that wrote a checkpoint.
            ckpt = self._setup_fake_checkpoint(cfg.output, step=1000)
            return 0

        with patch("tether.finetune.run._run_lerobot_training", side_effect=_fake_train), \
             patch(
                 "tether.finetune.run._auto_export",
                 return_value=(tmp_path / "export" / "model.onnx", None),
             ):
            result = run_finetune(cfg)

        assert result.status == "ok"
        assert result.final_checkpoint_path is not None
        assert result.final_checkpoint_path.name == "pretrained_model"
        assert result.onnx_path is not None
        assert result.training_log_path is not None

    def test_successful_training_but_no_checkpoint_fails(self, tmp_path):
        """If lerobot-train exits 0 but produces no checkpoint, that's a
        bug we want to surface — not report success."""
        cfg = self._cfg(tmp_path)
        with patch("tether.finetune.run._run_lerobot_training", return_value=0):
            result = run_finetune(cfg)
        assert result.status == "training_failed"
        assert "no checkpoint found" in (result.error or "")

    def test_export_failure_flagged(self, tmp_path):
        cfg = self._cfg(tmp_path)

        def _fake_train(cfg, log_path, **kwargs):
            self._setup_fake_checkpoint(cfg.output)
            return 0

        with patch("tether.finetune.run._run_lerobot_training", side_effect=_fake_train), \
             patch(
                 "tether.finetune.run._auto_export",
                 return_value=(None, "torch.onnx.export raised: OOM"),
             ):
            result = run_finetune(cfg)
        assert result.status == "export_failed"
        assert "OOM" in (result.error or "")

    def test_skip_export_flag(self, tmp_path):
        cfg = self._cfg(tmp_path, skip_export=True)

        def _fake_train(cfg, log_path, **kwargs):
            self._setup_fake_checkpoint(cfg.output)
            return 0

        auto_export_mock = MagicMock()
        with patch("tether.finetune.run._run_lerobot_training", side_effect=_fake_train), \
             patch("tether.finetune.run._auto_export", auto_export_mock):
            result = run_finetune(cfg)

        assert result.status == "ok"
        assert result.onnx_path is None
        auto_export_mock.assert_not_called()

    def test_pinned_remote_sources_are_resolved_and_recorded(self, tmp_path):
        cfg = self._cfg(
            tmp_path,
            base_revision="base-sha",
            dataset_revision="dataset-sha",
            skip_export=True,
        )
        resolved = tmp_path / "cache" / "base-sha"
        resolved.mkdir(parents=True)
        captured = {}

        def _fake_train(resolved_cfg, log_path, **kwargs):
            captured["cfg"] = resolved_cfg
            self._setup_fake_checkpoint(resolved_cfg.output)
            return 0

        with patch("huggingface_hub.snapshot_download", return_value=str(resolved)) as download, \
             patch("tether.finetune.run._run_lerobot_training", side_effect=_fake_train):
            result = run_finetune(cfg)

        assert result.status == "ok"
        download.assert_called_once_with("lerobot/smolvla_base", revision="base-sha")
        assert captured["cfg"].base == str(resolved)
        assert captured["cfg"].dataset_revision == "dataset-sha"
        receipt = json.loads((tmp_path / "training-source.json").read_text())
        assert receipt["repository"] == "lerobot/smolvla_base"
        assert receipt["revision"] == "base-sha"
        assert receipt["dataset_revision"] == "dataset-sha"


class TestCliWiring:
    """The `tether finetune` subcommand should be registered on the main
    typer app and showable via --help without a functional lerobot install."""

    def test_finetune_help_works(self):
        from typer.testing import CliRunner
        from tether.cli import app as cli_app
        runner = CliRunner()
        result = runner.invoke(cli_app, ["finetune", "--help"], terminal_width=300, env={"COLUMNS": "300"})
        assert result.exit_code == 0
        assert "base" in result.output.lower()
        assert "dataset" in result.output.lower()
        assert "output" in result.output.lower()

    @pytest.mark.parametrize("precision_value", ["bf16", "fp32"])
    def test_finetune_cli_rejects_precision_flag(self, tmp_path, precision_value):
        from typer.testing import CliRunner

        from tether.cli import app as cli_app

        runner = CliRunner()
        result = runner.invoke(
            cli_app,
            [
                "finetune",
                "--base",
                "lerobot/smolvla_base",
                "--dataset",
                "lerobot/libero",
                "--output",
                str(tmp_path / "out"),
                "--precision",
                precision_value,
            ],
            terminal_width=300,
            env={"COLUMNS": "300"},
        )
        assert result.exit_code != 0
        assert "not supported" in result.output.lower()
        assert "precision" in result.output.lower()
