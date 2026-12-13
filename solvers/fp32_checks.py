"""Precision controls and independent loss checks for the FP32 runs."""

import os

import numpy as np


def configure_tf32(torch):
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError("NVIDIA_TF32_OVERRIDE must be zero before importing PyTorch")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise RuntimeError("The inherited cuBLAS TF32 override must be removed")

    backends = torch.backends
    matmul, cudnn = backends.cuda.matmul, backends.cudnn
    if hasattr(matmul, "fp32_precision"):
        backends.fp32_precision = "ieee"
        matmul.fp32_precision = "ieee"
        cudnn.fp32_precision = "ieee"
        cudnn.conv.fp32_precision = "ieee"
        if (
            backends.fp32_precision,
            matmul.fp32_precision,
            cudnn.fp32_precision,
            cudnn.conv.fp32_precision,
        ) != ("ieee",) * 4:
            raise RuntimeError(
                "Could not verify IEEE FP32 for CUDA matmul and cuDNN convolution"
            )
        return dict(
            api="fp32_precision",
            matmul=matmul.fp32_precision,
            cudnn_convolution=cudnn.conv.fp32_precision,
        )

    matmul.allow_tf32 = False
    cudnn.allow_tf32 = False
    if matmul.allow_tf32 is not False or cudnn.allow_tf32 is not False:
        raise RuntimeError(
            "Could not verify disabled TF32 for CUDA matmul and cuDNN convolution"
        )
    return dict(
        api="allow_tf32", matmul=matmul.allow_tf32, cudnn_convolution=cudnn.allow_tf32
    )


def audit(problem, loss, pack, step):
    # The training calculation is FP32. Use FP64 for the independent CPU sum.
    precision = np.finfo(np.float32)
    rtol = 32 * float(precision.eps)
    atol = float(precision.tiny)
    comparisons = {}
    for name, raw in pack["residuals"].items():
        residual = raw.detach().cpu().numpy()
        observed = pack["terms"][name].detach().cpu().numpy()
        if residual.dtype != np.float32 or observed.dtype != np.float32:
            raise RuntimeError(f"{name} residual or MSE is not FP32")
        values = residual.astype(np.float64)
        unweighted = float(np.sum(values * values) / values.size)
        importance = pack.get("importance", {}).get(name)
        if importance is not None:
            weights = importance.detach().cpu().numpy().astype(np.float64)
            if not np.isfinite(weights).all() or (weights <= 0).any():
                raise RuntimeError("Invalid detached importance weight")
            if importance.requires_grad:
                raise RuntimeError("Importance probabilities must be detached")
            independent = float(np.sum(values * values * weights) / values.size)
        else:
            independent = unweighted
        trainer = float(observed)
        if not np.isfinite(independent) or not np.isclose(
            trainer, independent, rtol=rtol, atol=atol
        ):
            raise RuntimeError(
                f"{name} MSE mismatch at step {step}: {trainer}, {independent}"
            )
        comparisons[name] = dict(
            count=int(values.size),
            trainer=trainer,
            independent=independent,
            unweighted_mean=unweighted,
            importance_applied=importance is not None,
            weighted_minus_unweighted=independent - unweighted,
            absolute_difference=abs(trainer - independent),
        )
    total = loss.detach().cpu().numpy()
    independent_total = sum(
        problem.weights[key] * row["independent"] for key, row in comparisons.items()
    )
    if total.dtype != np.float32 or not np.isclose(
        float(total), independent_total, rtol=rtol, atol=atol
    ):
        raise RuntimeError(
            f"Weighted loss mismatch at step {step}: {total}, {independent_total}"
        )
    return dict(
        step=step,
        weights=problem.weights,
        terms=comparisons,
        total=float(total),
        independent_total=independent_total,
        rtol=rtol,
        atol=atol,
        passed=True,
        source="actual FP32 training loop, independently summed in NumPy FP64",
    )
