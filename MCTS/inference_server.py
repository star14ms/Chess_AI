import logging
import queue
import sys
import threading
import time
import traceback
import uuid
import os
from typing import Optional

import numpy as np
import torch
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

# Lazy import for torch_xla (TPU); only used when inference_server_device is "xla"
_torch_xla = None

def _get_torch_xla():
    global _torch_xla
    if _torch_xla is None:
        try:
            import torch_xla.core.xla_model as xm
            _torch_xla = xm
        except ImportError:
            _torch_xla = False
    return _torch_xla if _torch_xla else None

def _create_network_from_cfg(cfg):
    if cfg.env.type == "chess":
        from MCTS.training_modules.chess import create_chess_network as create_network
    elif cfg.env.type == "gomoku":
        from MCTS.training_modules.gomoku import create_gomoku_network as create_network
    else:
        raise ValueError(f"Unsupported environment type: {cfg.env.type}")
    return create_network


def _resolve_self_play_dtype(cfg, device_str: str) -> torch.dtype:
    """Resolve self-play inference dtype.

    null/auto: float16 on cuda/mps, float32 elsewhere (TPU/XLA, CPU).
    "float16"/"fp16"/"half", "bfloat16"/"bf16" (native 16-bit type on TPU), else float32.
    """
    dtype_str = cfg.training.get("self_play_dtype") if cfg else None
    if dtype_str in (None, "", "null", "auto"):
        ds = (device_str or "").lower()
        if "cuda" in ds or ds == "mps":
            return torch.float16
        return torch.float32
    name = str(dtype_str).lower()
    if name in ("float16", "fp16", "half"):
        return torch.float16
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    return torch.float32


def cast_inference_network(network, dtype: torch.dtype):
    """Cast a self-play network to a 16-bit inference dtype (no-op for float32)."""
    if dtype in (torch.float16, torch.bfloat16):
        network.to(dtype)
    return network


def _state_dict_has_nan_or_inf(state_dict: dict) -> bool:
    """Check if any tensor in state_dict contains NaN or Inf. Used to reject corrupted checkpoints."""
    for v in state_dict.values():
        if isinstance(v, torch.Tensor):
            try:
                v_cpu = v.cpu()  # Materialize TPU/XLA tensors before checking
                if torch.isnan(v_cpu).any().item() or torch.isinf(v_cpu).any().item():
                    return True
            except Exception:
                pass  # If we can't check (e.g. TPU sync fails), assume OK
    return False


def inference_server_worker(
    checkpoint_path: str,
    cfg,
    device_str: str,
    request_queue,
    stop_event,
    max_batch_size: int,
    min_batch_size: int,
    max_wait_ms: int,
    reply_queues_by_worker: dict,
    initial_state_dict: Optional[dict] = None,
    logging_enabled: bool = False,
    ready_event=None,
):
    def _log_err(msg: str):
        print(msg, file=sys.stderr, flush=True)
        if logging_enabled:
            logger.error(msg)

    try:
        # Ensure logging works in spawned subprocess
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="%(message)s")

        if isinstance(cfg, dict) and not OmegaConf.is_config(cfg):
            cfg = OmegaConf.create(cfg)

        # Verify CUDA is available when using cuda device (common cause of silent failure in spawn)
        if "cuda" in (device_str or "").lower() and not torch.cuda.is_available():
            _log_err(
                f"InferenceServer: CUDA requested ({device_str}) but torch.cuda.is_available() is False. "
                "Check that you are on a GPU kernel (e.g. Kaggle GPU or TPU+GPU)."
            )
            if ready_event is not None:
                ready_event.set()  # Signal so main process does not hang
            return

        create_network = _create_network_from_cfg(cfg)
        device = torch.device(device_str)
        network = create_network(cfg, device)
        if initial_state_dict is not None:
            try:
                network.load_state_dict(initial_state_dict)
            except Exception as e:
                if logging_enabled:
                    logger.warning(f"InferenceServer: load_state_dict failed: {e}")
        network.to(device).eval()
        inference_dtype = _resolve_self_play_dtype(cfg, device_str)
        cast_inference_network(network, inference_dtype)

        last_mtime = 0.0
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                last_mtime = os.path.getmtime(checkpoint_path)
            except Exception:
                last_mtime = 0.0

        max_wait_s = max(0.001, max_wait_ms / 1000.0)
        batch_count = 0
        total_inferences = 0
        total_inferences_at_last_log = 0
        log_interval = 1000
        log_interval_start = time.monotonic() if logging_enabled else 0.0

        if logging_enabled:
            logger.info(f"InferenceServer: max_wait_ms={max_wait_ms} (max_wait_s={max_wait_s})")

        if ready_event is not None:
            ready_event.set()

        while not stop_event.is_set():
            # Hot-reload weights if checkpoint updated
            try:
                if checkpoint_path and os.path.exists(checkpoint_path):
                    mtime = os.path.getmtime(checkpoint_path)
                    if mtime > last_mtime:
                        try:
                            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
                            sd = ckpt.get("model_state_dict")
                            if sd is not None and not _state_dict_has_nan_or_inf(sd):
                                network.load_state_dict(sd)
                                network.to(device).eval()
                                cast_inference_network(network, inference_dtype)
                                last_mtime = mtime
                            elif sd is not None and logging_enabled:
                                logger.warning("InferenceServer: Rejected checkpoint with NaN/Inf - keeping previous weights")
                        except Exception:
                            pass
            except Exception:
                pass

            # Collect a batch of requests
            pending = []
            try:
                req = request_queue.get(timeout=max_wait_s)
                pending.append(req)
            except queue.Empty:
                continue
            except Exception:
                continue

            # Wait up to max_wait_s for more requests. Use explicit polling + sleep so we
            # actually spend the wait time (multiprocessing.Queue.get(timeout) can return
            # early on some platforms). This allows requests from multiple workers to accumulate.
            # When we have fewer than min_batch_size, extend deadline once to avoid small batches.
            deadline = time.monotonic() + max_wait_s
            deadline_extended = False
            while len(pending) < max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if len(pending) < min_batch_size and not deadline_extended:
                        deadline = time.monotonic() + max_wait_s
                        deadline_extended = True
                    else:
                        break
                try:
                    req = request_queue.get(timeout=min(0.05, remaining))
                    pending.append(req)
                except queue.Empty:
                    time.sleep(max(0, min(0.05, remaining)))
                except Exception as e:
                    if logging_enabled:
                        logger.warning(f"InferenceServer: collection loop exception: {e}")
                    break

            obs_list = []
            sizes = []
            for req in pending:
                obs = req.get("obs")
                if obs is None:
                    sizes.append(0)
                    obs_list.append(None)
                    continue
                if obs.ndim == 3:
                    obs = obs[None, ...]
                sizes.append(obs.shape[0])
                obs_list.append(obs)

            # Filter out invalid requests
            valid_pairs = [(req, obs, size) for req, obs, size in zip(pending, obs_list, sizes) if size > 0]
            if not valid_pairs:
                continue

            obs_batch = np.concatenate([obs for _, obs, _ in valid_pairs], axis=0)
            obs_tensor = torch.from_numpy(obs_batch).to(device=device, dtype=inference_dtype)
            with torch.no_grad():
                policy_logits, value_preds = network(obs_tensor)
            policy_np = policy_logits.detach().float().cpu().numpy()
            value_np = value_preds.detach().float().cpu().numpy()

            offset = 0
            for req, _obs, size in valid_pairs:
                worker_id = req.get("worker_id")
                request_id = req.get("id")
                if size <= 0:
                    offset += size
                    continue
                reply_queue = reply_queues_by_worker.get(worker_id) if worker_id is not None else None
                if reply_queue is None:
                    offset += size
                    continue
                pol_slice = policy_np[offset:offset + size]
                val_slice = value_np[offset:offset + size]
                try:
                    reply_queue.put((request_id, pol_slice, val_slice))
                except Exception:
                    pass
                offset += size

            if logging_enabled:
                batch_count += 1
                num_requests = len(valid_pairs)
                combined_obs = sum(s for _, _, s in valid_pairs)
                total_inferences += combined_obs
                avg_obs = total_inferences / batch_count
                worker_ids = [req.get("worker_id") for req, _, _ in valid_pairs if req.get("worker_id") is not None]
                unique_workers = len(set(worker_ids)) if worker_ids else "?"
                if batch_count % log_interval == 0:
                    elapsed_s = time.monotonic() - log_interval_start
                    obs_in_interval = total_inferences - total_inferences_at_last_log
                    obs_per_s = obs_in_interval / elapsed_s if elapsed_s > 0 else 0
                    batches_per_s = log_interval / elapsed_s if elapsed_s > 0 else 0
                    total_inferences_at_last_log = total_inferences
                    log_interval_start = time.monotonic()
                    logger.info(
                        f"InferenceServer: obs={combined_obs} (from {num_requests} requests, {unique_workers} workers), "
                        f"avg_batch={avg_obs:.1f} | last {log_interval} batches in {elapsed_s:.2f}s (~{batches_per_s:.1f} batch/s, ~{obs_per_s:.1f} obs/s)"
                    )

            if device.type == "cuda":
                try:
                    torch.cuda.synchronize(device)
                except Exception:
                    pass
    except Exception as e:
        _log_err(f"InferenceServer: Fatal error: {e}\n{traceback.format_exc()}")
        if ready_event is not None:
            ready_event.set()
        raise


def inference_server_worker_tpu(
    checkpoint_path: str,
    cfg,
    device_str: str,
    request_queue,
    stop_event,
    max_batch_size: int,
    min_batch_size: int,
    max_wait_ms: int,
    reply_queues_by_worker: dict,
    initial_state_dict: Optional[dict] = None,
    tpu_lock: Optional[threading.Lock] = None,
    logging_enabled: bool = False,
):
    """TPU variant of inference server. Runs in a thread (not process) since TPU cannot be shared across processes.
    Uses tpu_lock to serialize TPU usage with the main training loop."""
    xm = _get_torch_xla()
    if xm is None:
        raise RuntimeError("torch_xla is required for TPU inference. Install with: pip install torch_xla")

    if isinstance(cfg, dict) and not OmegaConf.is_config(cfg):
        cfg = OmegaConf.create(cfg)

    create_network = _create_network_from_cfg(cfg)
    device = xm.xla_device()
    network = create_network(cfg, device)
    if initial_state_dict is not None:
        try:
            network.load_state_dict(initial_state_dict)
        except Exception:
            pass
    network.to(device).eval()
    inference_dtype = _resolve_self_play_dtype(cfg, device_str)
    cast_inference_network(network, inference_dtype)

    last_mtime = 0.0
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            last_mtime = os.path.getmtime(checkpoint_path)
        except Exception:
            last_mtime = 0.0

    max_wait_s = max(0.001, max_wait_ms / 1000.0)
    lock = tpu_lock if tpu_lock is not None else threading.Lock()
    batch_count = 0
    total_inferences = 0
    total_inferences_at_last_log = 0
    log_interval = 1000
    log_interval_start = time.monotonic() if logging_enabled else 0.0

    if logging_enabled:
        logger.info(f"InferenceServer(TPU): max_wait_ms={max_wait_ms} (max_wait_s={max_wait_s})")

    while not stop_event.is_set():
        try:
            if checkpoint_path and os.path.exists(checkpoint_path):
                mtime = os.path.getmtime(checkpoint_path)
                if mtime > last_mtime:
                    try:
                        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                        network.load_state_dict(ckpt["model_state_dict"])
                        network.to(device).eval()
                        cast_inference_network(network, inference_dtype)
                        last_mtime = mtime
                    except Exception:
                        pass
        except Exception:
            pass

        pending = []
        try:
            req = request_queue.get(timeout=max_wait_s)
            pending.append(req)
        except queue.Empty:
            continue
        except Exception:
            continue

        deadline = time.monotonic() + max_wait_s
        deadline_extended = False
        while len(pending) < max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if len(pending) < min_batch_size and not deadline_extended:
                    deadline = time.monotonic() + max_wait_s
                    deadline_extended = True
                else:
                    break
            try:
                req = request_queue.get(timeout=min(0.05, remaining))
                pending.append(req)
            except queue.Empty:
                time.sleep(max(0, min(0.05, remaining)))
            except Exception as e:
                if logging_enabled:
                    logger.warning(f"InferenceServer(TPU): collection loop exception: {e}")
                break

        obs_list = []
        sizes = []
        for req in pending:
            obs = req.get("obs")
            if obs is None:
                sizes.append(0)
                obs_list.append(None)
                continue
            if obs.ndim == 3:
                obs = obs[None, ...]
            sizes.append(obs.shape[0])
            obs_list.append(obs)

        valid_pairs = [(req, obs, size) for req, obs, size in zip(pending, obs_list, sizes) if size > 0]
        if not valid_pairs:
            continue

        obs_batch = np.concatenate([obs for _, obs, _ in valid_pairs], axis=0)
        obs_tensor = torch.from_numpy(obs_batch).to(dtype=inference_dtype, device=device)

        with lock:
            with torch.no_grad():
                policy_logits, value_preds = network(obs_tensor)
            xm.mark_step()
            policy_np = policy_logits.detach().float().cpu().numpy()
            value_np = value_preds.detach().float().cpu().numpy()

        offset = 0
        for req, _obs, size in valid_pairs:
            worker_id = req.get("worker_id")
            request_id = req.get("id")
            if size <= 0:
                offset += size
                continue
            reply_queue = reply_queues_by_worker.get(worker_id) if worker_id is not None else None
            if reply_queue is None:
                offset += size
                continue
            pol_slice = policy_np[offset:offset + size]
            val_slice = value_np[offset:offset + size]
            try:
                reply_queue.put((request_id, pol_slice, val_slice))
            except Exception:
                pass
            offset += size

        if logging_enabled:
            batch_count += 1
            num_requests = len(valid_pairs)
            combined_obs = sum(s for _, _, s in valid_pairs)
            total_inferences += combined_obs
            avg_obs = total_inferences / batch_count
            worker_ids = [req.get("worker_id") for req, _, _ in valid_pairs if req.get("worker_id") is not None]
            unique_workers = len(set(worker_ids)) if worker_ids else "?"
            if batch_count % log_interval == 0:
                elapsed_s = time.monotonic() - log_interval_start
                obs_in_interval = total_inferences - total_inferences_at_last_log
                obs_per_s = obs_in_interval / elapsed_s if elapsed_s > 0 else 0
                batches_per_s = log_interval / elapsed_s if elapsed_s > 0 else 0
                total_inferences_at_last_log = total_inferences
                log_interval_start = time.monotonic()
                logger.info(
                    f"InferenceServer(TPU): obs={combined_obs} (from {num_requests} requests, {unique_workers} workers), "
                    f"avg_batch={avg_obs:.1f} | last {log_interval} batches in {elapsed_s:.2f}s (~{batches_per_s:.1f} batch/s, ~{obs_per_s:.1f} obs/s)"
                )


class InferenceClient:
    """Client for sending inference requests to the server. Thread-safe for concurrent predict() calls."""

    def __init__(
        self,
        request_queue,
        reply_queue,
        timeout_s: float = 30.0,
        worker_id: Optional[int] = None,
        pause_for_training=None,
    ):
        self.request_queue = request_queue
        self.reply_queue = reply_queue
        self.timeout_s = timeout_s
        self.worker_id = worker_id
        self.pause_for_training = pause_for_training
        self._lock = threading.Lock()
        self._reply_stash = {}  # request_id -> (pol_np, val_np) for out-of-order replies

    def predict(self, obs_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Block new requests while training uses TPU (allows inference queue to drain)
        if self.pause_for_training is not None:
            while self.pause_for_training.is_set():
                time.sleep(0.1)
        obs_np = obs_batch.detach().cpu().numpy()
        request_id = uuid.uuid4().hex
        req = {
            "id": request_id,
            "obs": obs_np,
        }
        if self.worker_id is not None:
            req["worker_id"] = self.worker_id
        self.request_queue.put(req)
        while True:
            with self._lock:
                if request_id in self._reply_stash:
                    pol_np, val_np = self._reply_stash.pop(request_id)
                    policy_logits = torch.from_numpy(pol_np)
                    value_preds = torch.from_numpy(val_np)
                    return policy_logits, value_preds
            resp_id, pol_np, val_np = self.reply_queue.get(timeout=self.timeout_s)
            with self._lock:
                if resp_id == request_id:
                    policy_logits = torch.from_numpy(pol_np)
                    value_preds = torch.from_numpy(val_np)
                    return policy_logits, value_preds
                self._reply_stash[resp_id] = (pol_np, val_np)
