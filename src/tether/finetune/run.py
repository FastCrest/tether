"""The run_finetune() orchestration.

v0.3 flow:
  1. Validate config (basic, not full preflight — that's v0.5)
  2. Invoke the chosen backend's fit() — currently lerobot only
  3. Locate the final checkpoint in <output>/checkpoints/
  4. Auto-invoke tether export on it unless skip_export=True
  5. Return a FinetuneResult with paths + status

v0.5 will add: preflight schema + memory + norm-stats check, parity-gate
at each checkpoint save, calibration-on-holdout, pluggable action-head
registry. See architecture doc Section D for the full target shape.
"""
from __future__ import annotations

from tether.finetune.lerobot_v3 import verify_local_dataset

import logging
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

from tether.finetune.config import FinetuneConfig, FinetuneResult

logger = logging.getLogger(__name__)


def _validate_config(cfg: FinetuneConfig) -> list[str]:
    """Cheap up-front checks. Returns list of error messages (empty = OK).

    Real preflight (checkpoint loading, dataset schema validation,
    memory budget) is v0.5; this just catches obvious misconfigurations
    before we spin up any training process.
    """
    errs: list[str] = []
    from tether.finetune.local_dataset import LocalDatasetError, validate_local_config
    try:
        validate_local_config(cfg)
    except LocalDatasetError as exc:
        errs.append(f"[{exc.code}] {exc}")
    is_distill = getattr(cfg, "phase", "train") == "distill"
    is_from_scratch = (
        getattr(cfg, "policy", "auto") != "auto"
        and getattr(cfg, "mode", "lora") == "full"
    )
    # base is inferred from teacher_export in distill mode, OR not needed
    # when training from-scratch (policy != 'auto' + mode='full').
    if not cfg.base and not is_distill and not is_from_scratch:
        errs.append(
            "base is required (e.g. lerobot/smolvla_base) for fine-tuning. "
            "For ACT-from-scratch training, set --policy act --mode full and "
            "leave --base empty."
        )
    if is_distill and not cfg.teacher_export:
        errs.append("teacher_export is required for phase='distill'")
    if not cfg.dataset:
        errs.append("dataset is required (e.g. lerobot/libero)")
    if cfg.num_steps <= 0:
        errs.append(f"num_steps must be > 0; got {cfg.num_steps}")
    if cfg.batch_size <= 0:
        errs.append(f"batch_size must be > 0; got {cfg.batch_size}")
    if cfg.mode not in ("lora", "lora-cross-embodiment", "full"):
        errs.append(
            f"mode must be one of lora|lora-cross-embodiment|full; got {cfg.mode!r}"
        )
    # v0.3 fine-tune supports LoRA on pretrained bases. `full` is now
    # permitted for from-scratch training (policy != 'auto').
    if not is_distill and cfg.mode != "lora" and not is_from_scratch:
        errs.append(
            f"v0.3 fine-tune supports --mode lora for pretrained bases. "
            f"For from-scratch training, also set --policy <name> (e.g. act). "
            f"Got mode={cfg.mode!r} policy={getattr(cfg, 'policy', 'auto')!r}."
        )
    if is_distill and cfg.mode != "full":
        errs.append(
            f"phase='distill' requires --mode full (SnapFlow trains full weights); got {cfg.mode!r}"
        )
    if cfg.backend != "lerobot":
        errs.append(
            f"v0.3 only supports --backend lerobot; {cfg.backend!r} lands in v0.5+"
        )
    if cfg.resume and (is_distill or cfg.backend != "lerobot"):
        errs.append("resume is supported only by the LeRobot fine-tuning backend")
    if cfg.resume and not (cfg.output / "training" / "checkpoints").is_dir():
        errs.append(
            "resume requires an existing output/training/checkpoints directory"
        )
    if cfg.precision not in ("bf16", "fp32"):
        errs.append(
            f"precision must be bf16 or fp32; got {cfg.precision!r}"
        )
    elif not is_distill and cfg.precision != "bf16":
        errs.append(
            f"precision={cfg.precision!r} is not supported for v0.3 LeRobot "
            "fine-tune (lerobot-train uses the policy config's precision; "
            "use phase='distill' / `tether distill --precision` for distillation)"
        )
    return errs


def _infer_policy_type(base: str) -> str:
    """Derive LeRobot's policy registry name from a model id.

    This metadata helper is retained for callers that need a short policy
    name. It is deliberately not used to select a pretrained policy on the
    LeRobot 0.5.1 CLI: ``--policy.path`` loads the type from the checkpoint.
    """
    base_lower = base.lower()
    if "smolvla" in base_lower:
        return "smolvla"
    if "pi05" in base_lower or "pi0.5" in base_lower or "pi_05" in base_lower:
        return "pi05"
    if "pi0" in base_lower:
        return "pi0"
    if "gr00t" in base_lower or "groot" in base_lower:
        # lerobot 0.5.1 can't load N1.6 per prior Step-3 finding; v0.6 work.
        return "gr00t_n1_5"
    raise ValueError(
        f"Could not infer policy type from base={base!r}. "
        "Supported identifiers include smolvla, pi0, pi05, and gr00t."
    )


def _build_lerobot_command(cfg: FinetuneConfig) -> list[str]:
    """Construct the lerobot-train invocation.

    lerobot-train accepts draccus-style CLI args (dotted keys). We
    translate our flat FinetuneConfig into the equivalent. Extra knobs
    not yet first-class in FinetuneConfig come through extra_lerobot_args.

    Schema targets lerobot 0.5.1 specifically (the version pinned in the
    Modal image). If lerobot's CLI shifts upstream, update here — the
    generated command is always surfaced in the training log so
    customers can reproduce manually.

    Key arg names per lerobot 0.5.1:
      --policy.path                    (pretrained checkpoint)
      --policy.type                    (from-scratch policy only)
      --optimizer.lr                   (NOT --policy.optimizer_lr)
      --peft.method_type=lora          (enables PEFT)
      --peft.r                         (LoRA rank)

    LeRobot's parser rejects using ``--policy.path`` and ``--policy.type``
    together. A pretrained command therefore selects the policy only by
    checkpoint path; LeRobot loads the policy type from that checkpoint's
    config. From-scratch commands select the policy only by type.

    cfg.precision is not passed through — lerobot 0.5.1 doesn't expose a
    top-level precision flag (it's baked into the policy config). The CLI
    rejects explicit ``--precision`` on ``tether finetune``, and
    ``_validate_config`` rejects non-default precision for ``phase='train'``
    rather than silently ignoring it. v0.5 will add per-policy precision
    overrides.
    """
    from tether.finetune.local_dataset import validate_local_config
    validate_local_config(cfg)
    local_export = None
    if cfg.dataset_root is not None:
        # Recheck immediately before emission. Callers must still keep exports
        # immutable: a path-based trainer is not a filesystem snapshot boundary.
        local_export = verify_local_dataset(cfg)
        from tether.finetune.preflight.schema import check_schema
        schema = check_schema(cfg)
        if schema.severity != "ok":
            from tether.finetune.local_dataset import LocalDatasetError
            raise LocalDatasetError("base-compatibility", schema.summary)

    explicit_policy = getattr(cfg, "policy", "auto")
    is_from_scratch = (explicit_policy != "auto" and cfg.mode == "full")

    # These select the policy and must be emitted exactly once by this
    # builder. In particular, LeRobot 0.5.1 rejects policy.path + policy.type,
    # while the older pretrained_* spellings are not valid selection flags.
    reserved_policy_args = {
        "policy.input_features",
        "policy.output_features",
        "policy.path",
        "policy.type",
        "policy.pretrained_path",
        "policy.pretrained_model_path",
    }
    conflicting_args = reserved_policy_args.intersection(cfg.extra_lerobot_args)
    if conflicting_args:
        names = ", ".join(sorted(conflicting_args))
        raise ValueError(
            f"extra_lerobot_args cannot override policy selection ({names}); "
            "use FinetuneConfig.base for pretrained policies or "
            "FinetuneConfig.policy for from-scratch policies"
        )

    # lerobot-train wants to OWN its output_dir (errors if pre-existing
    # and resume=False). We keep cfg.output as the tether orchestration
    # root, and give lerobot a subdirectory it creates fresh on each run.
    lerobot_output = cfg.output / "training"

    # lerobot validates that --policy.repo_id is set (used for Hub
    # uploading). We don't push to Hub, but the validator runs anyway.
    # Pass a placeholder derived from the output dir name.
    # Customers who want to auto-push can override via extra_lerobot_args.
    if cfg.resume and local_export is not None:
        import json
        candidates = sorted(p for p in (lerobot_output / "checkpoints").glob("*")
                            if p.is_dir() and not p.is_symlink() and p.name.isdigit())
        for checkpoint in reversed(candidates):
            required = ("training_step.json", "optimizer_state.safetensors", "optimizer_param_groups.json", "rng_state.safetensors")
            if cfg.policy != "tdmpc":
                required += ("scheduler_state.json",)
            if not all((checkpoint / "training_state" / name).is_file() for name in required):
                continue
            config_path = checkpoint / "pretrained_model/train_config.json"
            if not config_path.is_file():
                continue
            saved = json.loads(config_path.read_text())
            if "eval_freq" in saved or "env_eval_freq" not in saved:
                raise ValueError("resume.lerobot_version: requires a LeRobot 0.6.1 trainer config, not a 0.5.1 checkpoint")
            recorded_step = json.loads((checkpoint / "training_state/training_step.json").read_text()).get("step")
            if type(recorded_step) is not int or recorded_step != int(checkpoint.name):
                raise ValueError("resume.training_step: checkpoint folder differs from trainer state")
            if saved.get("policy", {}).get("type") != cfg.policy:
                raise ValueError("resume.policy.type: checkpoint family differs from reviewed recipe")
            if Path(saved["dataset"]["root"]).resolve() != Path(cfg.dataset_root).resolve():
                raise ValueError("resume.dataset.root: checkpoint dataset differs from immutable snapshot")
            if not saved.get("output_dir") or Path(saved["output_dir"]).resolve() != lerobot_output.resolve():
                raise ValueError("resume.output_dir: checkpoint differs from the reviewed job directory")
            for key, expected in (("steps", cfg.num_steps), ("batch_size", cfg.batch_size), ("seed", cfg.seed)):
                if saved.get(key) != expected:
                    raise ValueError(f"resume.{key}: checkpoint differs from reviewed settings")
            for key, expected in cfg.extra_lerobot_args.items():
                if isinstance(expected, str):
                    try:
                        expected = json.loads(expected)
                    except json.JSONDecodeError:
                        pass
                actual = saved
                for part in key.split("."):
                    actual = actual.get(part) if isinstance(actual, dict) else None
                if actual != expected:
                    raise ValueError(f"resume.{key}: checkpoint differs from reviewed settings")
            return ["lerobot-train", f"--config_path={config_path}", "--resume=true"]
        raise ValueError("resume.checkpoint: no complete numeric trainer checkpoint; retain previous checkpoint and retry")

    repo_id = f"local/{cfg.output.name}"

    cmd = [
        "lerobot-train",
        f"--policy.repo_id={repo_id}",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id={cfg.dataset}",
        f"--output_dir={lerobot_output}",
        f"--steps={cfg.num_steps}",
        f"--batch_size={cfg.batch_size}",
        f"--optimizer.lr={cfg.learning_rate}",
        f"--seed={cfg.seed}",
    ]
    if is_from_scratch:
        cmd.append(f"--policy.type={explicit_policy}")
    else:
        # LeRobot 0.5.1 loads both config and weights through policy.path.
        cmd.append(f"--policy.path={cfg.base}")
        # Foundation checkpoints carry the feature names of their pretraining
        # embodiment. LeRobot's documented PEFT path clears those fields so it
        # derives camera, state, and action features from the selected dataset.
        cmd.append("--policy.input_features=null")
        cmd.append("--policy.output_features=null")
    if local_export is not None:
        cmd.append(f"--dataset.root={local_export['dataset_root']}")
    if cfg.dataset_revision:
        cmd.append(f"--dataset.revision={cfg.dataset_revision}")
    if is_from_scratch and explicit_policy == "act" and cfg.chunk_size:
        # ACT (and similar chunked policies) need chunk_size; pretrained bases
        # bake this in. auto_soarm convention (per its train.py): set
        # n_action_steps == chunk_size so ACTConfig.__post_init__ doesn't
        # reject the default n_action_steps=100 against a smaller chunk_size.
        cmd.append(f"--policy.chunk_size={cfg.chunk_size}")
        cmd.append(f"--policy.n_action_steps={cfg.chunk_size}")
    if cfg.mode == "lora":
        cmd.extend([
            "--peft.method_type=lora",
            f"--peft.r={cfg.lora_rank}",
        ])
    if cfg.resume:
        cmd.append("--resume=true")
    for k, v in cfg.extra_lerobot_args.items():
        cmd.append(f"--{k}={v}")
    return cmd


def _run_lerobot_training(
    cfg: FinetuneConfig,
    log_path: Path,
    *,
    env: dict[str, str] | None = None,
) -> int:
    """Invoke lerobot-train via subprocess. Streams stdout to log file
    and the root logger. Returns the subprocess exit code.
    """
    cmd = _build_lerobot_command(cfg)
    logger.info("[finetune] exec: %s", " ".join(cmd))
    if cfg.dataset_root is not None:
        import os
        env = dict(os.environ if env is None else env)
        # LeRobot must never recover missing local data by downloading it. Base
        # weights are resolved above; offline mode also refuses uncached weights.
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        log.write("# tether finetune — lerobot-train invocation\n")
        log.write(f"# cmd: {' '.join(cmd)}\n\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            # Mirror to our logger at INFO — customers see progress.
            logger.info(line.rstrip())
        proc.wait()
        return proc.returncode


def _locate_checkpoint(output_dir: Path) -> Path | None:
    """Find the final lerobot checkpoint.

    The tether orchestration dir layout:
        <output>/
            training/               <- lerobot's output_dir
                checkpoints/
                    <step>/pretrained_model/  <- the actual ckpt
            training_log.jsonl
            export/                 <- tether export output (later)

    We pick the highest-numbered step. Older layouts (where tether
    itself was the lerobot output_dir) are also tolerated.
    """
    for base in (output_dir / "training" / "checkpoints",
                 output_dir / "checkpoints"):
        if base.exists():
            ckpt_root = base
            break
    else:
        return None
    # lerobot writes step-number dirs like '000200' plus a 'last'
    # pointer (symlink or alias). Prefer numeric dirs — 'last' doesn't
    # resolve reliably on Modal volumes and has no content of its own.
    step_dirs = [
        p for p in ckpt_root.iterdir()
        if p.is_dir() and p.name.isdigit()
    ]
    if not step_dirs:
        # Fall back: any dir, including 'last' if that's all we have.
        step_dirs = [p for p in ckpt_root.iterdir() if p.is_dir()]
    if not step_dirs:
        return None
    try:
        step_dirs.sort(key=lambda p: int(p.name))
    except ValueError:
        step_dirs.sort(key=lambda p: p.stat().st_mtime)
    final = step_dirs[-1] / "pretrained_model"
    if final.exists():
        return final
    return step_dirs[-1]


def _merge_lora_adapter(checkpoint: Path, base_model_id: str) -> tuple[Path | None, str | None]:
    """Merge a LoRA adapter checkpoint into the base model weights.

    lerobot-train writes LoRA fine-tunes as adapter_model.safetensors +
    adapter_config.json — only the LoRA deltas, no base weights. tether
    export needs a self-contained checkpoint (with model.safetensors),
    so we load base + apply adapter + merge + save.

    Returns (merged_checkpoint_path, error). On success error is None.
    Writes merged weights to `<checkpoint>/merged/`.
    """
    adapter_cfg = checkpoint / "adapter_config.json"
    adapter_weights = checkpoint / "adapter_model.safetensors"
    if not (adapter_cfg.exists() and adapter_weights.exists()):
        # Not a LoRA checkpoint — caller can use it directly.
        return checkpoint, None

    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from peft import PeftModel
    except ImportError as exc:
        return None, f"LoRA merge requires lerobot + peft: {exc}"

    merged_dir = checkpoint / "merged"
    if merged_dir.exists() and any(merged_dir.iterdir()):
        logger.info("[finetune] merged LoRA already exists at %s", merged_dir)
        return merged_dir, None

    try:
        logger.info("[finetune] Merging LoRA adapter into %s base", base_model_id)
        policy = SmolVLAPolicy.from_pretrained(base_model_id)
        # Apply adapter. PeftModel.from_pretrained handles the adapter
        # config + weights.
        merged_policy = PeftModel.from_pretrained(policy, str(checkpoint))
        merged_policy = merged_policy.merge_and_unload()
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_policy.save_pretrained(str(merged_dir))
        # Also copy the pre/post processors + config that lerobot wrote
        # so the merged dir is self-contained for downstream loading.
        import shutil
        for name in (
            "config.json",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
            "train_config.json",
        ):
            src = checkpoint / name
            if src.exists():
                shutil.copy(src, merged_dir / name)
        # Copy processor safetensors (lerobot suffixes them with step numbers).
        for src in checkpoint.glob("policy_*_processor.safetensors"):
            shutil.copy(src, merged_dir / src.name)
        logger.info("[finetune] LoRA merged to %s", merged_dir)
        return merged_dir, None
    except Exception as exc:
        return None, f"LoRA merge raised: {type(exc).__name__}: {exc}"


def _auto_export(checkpoint: Path, cfg: FinetuneConfig) -> tuple[Path | None, str | None]:
    """Run tether's existing monolithic export on the fine-tuned checkpoint.

    Returns (onnx_path, error). On success, error is None. If the
    checkpoint is a LoRA adapter (adapter_model.safetensors without
    full base weights), merges it into the base model first.
    """
    # LoRA checkpoints need the base merged in before export can find
    # self-contained weights.
    merged, merge_err = _merge_lora_adapter(checkpoint, cfg.base)
    if merge_err:
        return None, merge_err
    export_src = merged or checkpoint

    try:
        from tether.exporters.monolithic import export_monolithic
    except ImportError as exc:
        return None, f"tether.exporters.monolithic import failed: {exc}"

    try:
        result = export_monolithic(
            model_id=str(export_src),
            output_dir=cfg.output / "export",
            target=cfg.target,
        )
        onnx_path = result.get("onnx_path") if isinstance(result, dict) else None
        if onnx_path is None:
            return None, "export_monolithic returned no onnx_path"
        return Path(onnx_path), None
    except Exception as exc:
        return None, f"export_monolithic raised: {type(exc).__name__}: {exc}"


def run_finetune(cfg: FinetuneConfig, *, hooks=None) -> FinetuneResult:
    """Run a fine-tune end-to-end: train → auto-export → receipt.

    v0.3 flow: SmolVLA LoRA via subprocess-lerobot-train, then tether
    export on the final checkpoint. No parity gate, no calibration, no
    pre-flight — those land in v0.5. A run_finetune() call that reaches
    cfg.num_steps + exports ONNX is a SUCCESS; anything else is an
    error with actionable details in FinetuneResult.error.

    Args:
      cfg: FinetuneConfig.
      hooks: optional HookRegistry. If None, an empty registry is
        created. The distill CLI attaches `libero_drop_gate` here
        before calling run_finetune.
    """
    errs = _validate_config(cfg)
    if errs:
        return FinetuneResult(
            status="aborted",
            output_dir=cfg.output,
            error="config validation failed:\n  " + "\n  ".join(errs),
        )

    cfg.output.mkdir(parents=True, exist_ok=True)
    if cfg.dataset_root is not None:
        try:
            identity = verify_local_dataset(cfg)
        except Exception as exc:
            return FinetuneResult(status="aborted", output_dir=cfg.output, error=f"Local dataset verification failed: {exc}")
        identity["dataset_repository"] = cfg.dataset
        identity["expected_features"] = cfg.dataset_features
        if not cfg.dataset_manifest_sha256:
            cfg = replace(cfg, dataset_content_sha256=identity["content_sha256"])
        (cfg.output / "training-dataset.json").write_text(json.dumps(identity, indent=2) + "\n")
    training_log = cfg.output / "training_log.jsonl"

    # Pre-flight validation (v0.5) — catches top customer pains before
    # any GPU time. Dry-run + skip flags supported.
    if not cfg.skip_preflight:
        from tether.finetune.preflight import run_preflight
        logger.info("[finetune] running preflight checks...")
        report = run_preflight(cfg)
        logger.info("[finetune] preflight:\n%s", report.render())
        # Persist for customer inspection.
        preflight_path = cfg.output / "preflight_report.txt"
        preflight_path.write_text(report.render() + "\n")
        if report.has_failures:
            return FinetuneResult(
                status="aborted",
                output_dir=cfg.output,
                error=report.error_message(),
            )
        if cfg.dry_run:
            logger.info("[finetune] dry_run=True; skipping training")
            return FinetuneResult(
                status="ok",
                output_dir=cfg.output,
                error=None,
            )

    if cfg.base_revision and cfg.base and not Path(cfg.base).expanduser().exists():
        from huggingface_hub import snapshot_download

        source = cfg.base
        resolved = snapshot_download(source, revision=cfg.base_revision)
        provenance = {
            "schema": 1,
            "repository": source,
            "revision": cfg.base_revision,
            "resolved_path": resolved,
            "dataset_repository": cfg.dataset,
            "dataset_revision": cfg.dataset_revision,
        }
        (cfg.output / "training-source.json").write_text(
            json.dumps(provenance, indent=2) + "\n"
        )
        cfg = replace(cfg, base=resolved)

    logger.info("[finetune] start: phase=%s base=%s dataset=%s output=%s steps=%d",
                cfg.phase, cfg.base, cfg.dataset, cfg.output, cfg.num_steps)
    t0 = time.time()

    # Route via resolve_backend() so both phase='train' (fine-tune) and
    # phase='distill' (SnapFlow, Phase B) share one orchestration path.
    # Backend.fit() writes training_log, fires hooks, returns the final
    # checkpoint path; postprocess.finalize() takes over from there.
    from tether.finetune.backends import TrainerContext, resolve_backend
    from tether.finetune.hooks import HookRegistry
    from tether.finetune.postprocess import finalize

    ctx = TrainerContext(
        config=cfg,
        hooks=hooks if hooks is not None else HookRegistry(),
        training_log_path=training_log,
        teacher_path=Path(cfg.teacher_export) if cfg.teacher_export else None,
    )
    backend = resolve_backend(cfg)
    ckpt_result = backend.fit(ctx)
    elapsed = time.time() - t0
    logger.info(
        "[finetune] training status=%s steps=%d elapsed=%.1fs",
        ckpt_result.status, ckpt_result.training_steps_completed, elapsed,
    )

    if ckpt_result.status != "ok":
        return FinetuneResult(
            status=ckpt_result.status,
            output_dir=cfg.output,
            training_steps_completed=ckpt_result.training_steps_completed,
            training_log_path=training_log,
            error=ckpt_result.error,
        )

    if cfg.dataset_root is not None:
        (ckpt_result.final_checkpoint_path / "training-dataset.json").write_text((cfg.output / "training-dataset.json").read_text())

    if cfg.skip_export:
        logger.info("[finetune] skip_export=True; done (no ONNX)")
        return FinetuneResult(
            status="ok",
            output_dir=cfg.output,
            training_steps_completed=ckpt_result.training_steps_completed,
            final_checkpoint_path=ckpt_result.final_checkpoint_path,
            training_log_path=training_log,
        )

    # Export + on_postprocess hook + VERIFICATION.md all live here.
    return finalize(ctx, ckpt_result)


__all__ = ["run_finetune"]
