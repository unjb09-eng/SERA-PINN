import os

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
import hashlib
import json
import math
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from common import ROOT, write_json, replace_retry, precision, stamp, model_hash
from physics import Problem, make_model
from evaluate import Evaluator

from fp32_checks import audit
from dynamic_sampling import prepare_step, sampling_state, remember_scores


def snapshot(path, model, optimizer, lr, step, cfg, problem, seed, sampling=None):
    path = Path(path)
    temp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    payload = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        step=step,
        config=cfg,
        problem=problem,
        seed=seed,
        lr=float(lr.detach().cpu()),
        rng_cpu=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state_all()
        if str(lr.device).startswith("cuda")
        else [],
        initialization=cfg["initialization"],
        sampling=sampling,
    )
    if path.name == "final.pt":
        payload = {key: payload[key] for key in ("model", "step", "config", "problem", "seed")}
    torch.save(payload, temp)
    replace_retry(temp, path)


def train(args, cfg):
    assert cfg["optimizer"] == "Adam" and cfg["dtype"] == "float32" and not cfg["tf32"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / "status.json").exists(), (
        "No duplicate launch or implicit overwrite"
    )
    environment = precision(args.device)
    stream = None
    if args.device == "cuda":
        stream = torch.cuda.Stream()
        torch.cuda.set_stream(stream)
    torch.manual_seed(args.seed)
    problem = Problem(args.problem, cfg, args.device, args.seed)
    model = make_model(args.problem, cfg).to(args.device)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    lr = torch.tensor(cfg["lr"], dtype=torch.float32, device=args.device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
        weight_decay=0,
        foreach=False,
        fused=False,
        capturable=args.device == "cuda",
    )
    start_step = 0
    evaluator = Evaluator(problem)
    code_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for d in ("samplers", "solvers")
        for p in (ROOT / d).rglob("*.py")
    }
    resolved = dict(
        **cfg,
        problem=args.problem,
        seed=args.seed,
        mode="main",
        initial_model_sha256=model_hash(model),
        parameter_count=sum(p.numel() for p in model.parameters()),
        code_sha256=code_hashes,
        train_weights=problem.weights,
        gt_in_training_objective=False,
        trace_initialization=0.0 if args.problem.startswith("truss") else None,
        points_per_update=problem.points_per_update,
    )
    write_json(output / "resolved_config.json", resolved)
    write_json(output / "environment.json", environment)
    np.savez_compressed(output / "training_points.npz", **problem.arrays)
    snapshot(
        output / "initial.pt",
        model,
        optimizer,
        lr,
        start_step,
        cfg,
        args.problem,
        args.seed,
        sampling=sampling_state(problem),
    )
    audits, history = [], []
    graph, loss, pack = None, None, None
    graph_updates = 0
    evaluation_seconds = checkpoint_seconds = 0.0
    started = stamp()
    nsteps = cfg["iterations"]
    write_json(
        output / "status.json",
        dict(
            state="running", step=0, total=nsteps, pid=os.getpid(), started_kst=started
        ),
    )
    sampling_trace = (output / "sampling_steps.jsonl").open(
        "w", encoding="utf-8", buffering=65536
    )
    try:
        metrics, _ = evaluator(model)
        history.append(
            dict(step=start_step, point_evaluations=problem.point_total, **metrics)
        )
        loop_clock = time.perf_counter()
        for step in range(start_step + 1, nsteps + 1):
            # Host RNG and copy_ stay outside CUDA capture/replay; tensor identity is fixed.
            sample_record = prepare_step(problem, step, model)
            if sample_record is not None and (
                step <= 5
                or step % cfg.get("sampling_trace_every", 1000) == 0
                or step == nsteps
            ):
                sampling_trace.write(
                    json.dumps(sample_record, separators=(",", ":")) + "\n"
                )
            capture = (
                args.device == "cuda"
                and cfg["cuda_graph"]
                and step == cfg["graph_eager_updates"] + 1
            )
            if graph is None:
                optimizer.zero_grad(set_to_none=True)
                problem.clear_input_grads()
                if capture:
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        loss, pack = problem.loss(model)
                        loss.backward()
                        optimizer.step()
                    graph.replay()
                    graph_updates += 1
                else:
                    loss, pack = problem.loss(model)
                    if step <= 3:
                        audits.append(audit(problem, loss, pack, step))
                    loss.backward()
                    optimizer.step()
            else:
                graph.replay()
                graph_updates += 1
            remember_scores(problem, pack)
            if step % cfg["lr_step"] == 0:
                lr.mul_(cfg["lr_gamma"])
            if step == nsteps:
                if args.device == "cuda":
                    torch.cuda.synchronize()
                ended = stamp()
                loop_elapsed = time.perf_counter() - loop_clock
                write_json(
                    output / "training_timer.json",
                    dict(
                        started_kst=started,
                        ended_kst=ended,
                        loop_wall_seconds=loop_elapsed,
                        includes_periodic_monitoring=True,
                        prior_evaluation_seconds=evaluation_seconds,
                        prior_checkpoint_seconds=checkpoint_seconds,
                        posttraining_analysis_excluded=True,
                        timing_performance_claim=False,
                    ),
                )
            if step in (4, 5, 100, nsteps) and step > 3:
                if args.device == "cuda":
                    torch.cuda.synchronize()
                audits.append(audit(problem, loss, pack, step))
            due = step % cfg["eval_every"] == 0 or step == nsteps
            if due:
                if args.device == "cuda":
                    torch.cuda.synchronize()
                value = float(loss.detach().cpu())
                if not math.isfinite(value):
                    raise FloatingPointError(f"Nonfinite loss at {step}")
                before = time.perf_counter()
                metrics, arrays = evaluator(model)
                evaluation_seconds += time.perf_counter() - before
                history.append(
                    dict(
                        step=step,
                        point_evaluations=problem.point_total,
                        candidate_evaluations=problem.candidate_evals,
                        last_preupdate_loss=value,
                        lr=float(lr.detach().cpu()),
                        **metrics,
                    )
                )
                write_json(output / "metrics.json", history)
            if step % cfg["progress_every"] == 0 or due:
                if args.device == "cuda":
                    torch.cuda.synchronize()
                value = float(loss.detach().cpu())
                if not math.isfinite(value):
                    raise FloatingPointError(f"Nonfinite loss at {step}")
                write_json(
                    output / "status.json",
                    dict(
                        state="running",
                        step=step,
                        total=nsteps,
                        pid=os.getpid(),
                        started_kst=started,
                        updated_kst=stamp(),
                        last_preupdate_loss=value,
                        latest_evaluated_step=history[-1]["step"],
                        latest_primary=history[-1]["primary"],
                    ),
                )
            if step % cfg["checkpoint_every"] == 0:
                before = time.perf_counter()
                snapshot(
                    output / f"checkpoint_{step:07d}.pt",
                    model,
                    optimizer,
                    lr,
                    step,
                    cfg,
                    args.problem,
                    args.seed,
                    sampling=sampling_state(problem),
                )
                checkpoint_seconds += time.perf_counter() - before
        snapshot(
            output / "final.pt",
            model,
            optimizer,
            lr,
            nsteps,
            cfg,
            args.problem,
            args.seed,
            sampling=sampling_state(problem),
        )
        steps = [int(v["step"].detach().cpu()) for v in optimizer.state.values()]
        assert steps and all(v == nsteps for v in steps), steps
        np.savez_compressed(output / "predictions.npz", **arrays)
        summary = dict(
            state="completed",
            sampler_final=sample_record,
            training_point_evaluations=problem.point_total,
            problem=args.problem,
            condition=cfg["condition"],
            seed=args.seed,
            step=nsteps,
            started_kst=started,
            ended_kst=ended,
            loop_wall_seconds_record_only=loop_elapsed,
            timing_claim_allowed=False,
            metrics=metrics,
            cuda_graph_updates=graph_updates,
            optimizer_steps=steps,
            initial_model_sha256=resolved["initial_model_sha256"],
            final_model_sha256=model_hash(model),
        )
        write_json(output / "loss_audit.json", audits)
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", summary)
        print(summary, flush=True)
    except BaseException:
        write_json(
            output / "status.json",
            dict(
                state="failed",
                step=locals().get("step", 0),
                pid=os.getpid(),
                error=traceback.format_exc(),
                updated_kst=stamp(),
            ),
        )
        raise
    finally:
        sampling_trace.close()
