"""FIFO executor with bounded GPU microbatches and source-owned cancellation.

Each caller owns one outstanding request. Compatible ready inputs are collected
for at most 3ms, evaluated in ONE network call, and split before postprocessing.
SYNC and RTC are separate groups; RTC delay/horizon/prefix are per row.
"""

from collections import deque
from concurrent.futures import CancelledError, Future, TimeoutError
from dataclasses import fields, is_dataclass
from threading import Condition, Thread
import time

import torch


def concatenate(values):
    """Concatenate already prepared B=1 tensor trees, retaining static layout."""
    first = values[0]
    if isinstance(first, torch.Tensor):
        if any(v.shape[0] != 1 or v.shape[1:] != first.shape[1:] for v in values):
            raise ValueError('Incompatible prepared tensor layouts')
        return torch.cat(values, dim=0)
    if first is None:
        if any(v is not None for v in values):
            raise ValueError('Incompatible optional prepared fields')
        return None
    if is_dataclass(first):
        return type(first)(**{f.name: concatenate([getattr(v, f.name) for v in values]) for f in fields(first)})
    if isinstance(first, dict):
        if any(v.keys() != first.keys() for v in values):
            raise ValueError('Incompatible prepared input keys')
        return {k: concatenate([v[k] for v in values]) for k in first}
    if isinstance(first, (list, tuple)):
        if any(len(v) != len(first) for v in values):
            raise ValueError('Incompatible prepared input lengths')
        return type(first)(concatenate([v[i] for v in values]) for i in range(len(first)))
    if any(v != first for v in values):
        raise ValueError('Incompatible static prepared fields')
    return first


def split_output(value, count):
    if isinstance(value, torch.Tensor):
        if value.shape[0] != count:
            raise ValueError('Network output batch dimension mismatch')
        return [value[i:i+1].detach().clone() for i in range(count)]
    if isinstance(value, dict):
        parts = {k: split_output(v, count) for k, v in value.items()}
        return [{k: v[i] for k, v in parts.items()} for i in range(count)]
    if isinstance(value, tuple):
        parts = [split_output(v, count) for v in value]
        return [tuple(v[i] for v in parts) for i in range(count)]
    raise TypeError('Unsupported network output tree')


class BatchInference:
    def __init__(self, owner, *, max_batch_size=4, capacity=None, wait_seconds=.003, external_worker=False):
        self.owner = owner
        self.max_batch_size, self.capacity, self.wait_seconds = max_batch_size, capacity, wait_seconds
        self.condition = Condition()
        self.queue = deque()
        self.closed = False
        self.external_worker = external_worker
        self.inflight = 0
        self.calls = self.rows = self.largest_batch = 0
        self.cancelled = self.failed = 0
        self.thread = owner._worker if external_worker else Thread(target=self._run, name='pi05-batch-model', daemon=True)
        if not external_worker:
            self.thread.start()

    def predict(self, batch, conditioning, mode, *, cancelled=None):
        future = Future()
        # PreparedPI05Input includes images, text, state and all memory masks.
        # Never re-run stateful processors on a concatenated raw batch.
        if conditioning.get('prepared_images') is None:
            raise ValueError('Batch serving requires finalized model inputs')
        with self.condition:
            if self.closed:
                raise RuntimeError('Batch executor closed')
            if self.capacity is not None and len(self.queue) >= self.capacity:
                raise RuntimeError('batch_busy: bounded input capacity exhausted')
            self.queue.append((mode, batch, conditioning, future, time.monotonic()))
            self.condition.notify()
        while True:
            if cancelled is not None and cancelled():
                # A launched CUDA call cannot be interrupted. Detach its result;
                # the owner still retains its tensors until the call completes.
                with self.condition:
                    if future.cancel():
                        self.cancelled += 1
                        self.queue = deque(item for item in self.queue if item[3] is not future)
                        self.condition.notify_all()
                raise CancelledError('Source session stopped or epoch changed')
            try:
                return future.result(timeout=.05)
            except TimeoutError:
                if future.done():
                    return future.result()  # A model-raised TimeoutError is terminal.

    def status(self):
        with self.condition:
            return dict(calls=self.calls, rows=self.rows, largest_batch=self.largest_batch,
                        max_batch_size=self.max_batch_size, queued=len(self.queue),
                        inflight=self.inflight, cancelled=self.cancelled, failed=self.failed,
                        oldest_wait_seconds=(max(0., time.monotonic()-self.queue[0][4])
                                             if self.queue else 0.),
                        worker_alive=self.thread.is_alive())

    def close(self):
        with self.condition:
            self.closed = True
            while self.queue:
                self.queue.popleft()[3].set_exception(RuntimeError('Batch executor closed'))
            self.condition.notify_all()
            if self.external_worker:
                if not self.condition.wait_for(lambda: self.inflight == 0, timeout=30):
                    raise TimeoutError('Batch model call has not stopped')
        if not self.external_worker:
            self.thread.join(timeout=30)
            if self.thread.is_alive():
                raise TimeoutError('Batch model call has not stopped')

    def _run(self):
        while self.run_once(timeout=None):
            pass

    def run_once(self, timeout=0):
        """Called by the existing CUDA-owning worker in production.

        A mutex alone does not make torch.compile CUDA graphs transferable
        between threads. Warmup and every batch replay retain one owner thread.
        """
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.queue, timeout)
            if self.closed or not self.queue:
                return False
            first = self.queue.popleft()
            group = [first]
            deadline = time.monotonic() + self.wait_seconds
            while len(group) < self.max_batch_size:
                # FIFO across independent sources and modes. Do not let newer
                # SYNC traffic overtake an older RTC request (or vice versa).
                if self.queue and self.queue[0][0] == first[0]:
                    group.append(self.queue.popleft())
                    continue
                if self.queue:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.closed:
                    break
                self.condition.wait(remaining)
            self.inflight += 1
        try:
            group = [item for item in group if not item[3].cancelled()]
            outputs = self._evaluate_once(group) if group else []
            with self.condition:
                for item, output in zip(group, outputs, strict=True):
                    if not item[3].cancelled():
                        item[3].set_result(output)
        except Exception as exc:
            with self.condition:
                self.failed += len(group)
                for item in group:
                    if not item[3].cancelled():
                        item[3].set_exception(exc)
        finally:
            with self.condition:
                self.inflight -= 1
                self.condition.notify_all()
        return True

    def _evaluate_once(self, group):
        count = len(group)
        options = [item[2] for item in group]
        if count == 1:
            kwargs = dict(options[0])
        else:
            kwargs = {'prepared_images': concatenate([v['prepared_images'] for v in options])}
            if any('noise' in v for v in options):
                kwargs['noise'] = concatenate([v['noise'] for v in options])
            if group[0][0] == 'RTC':
                delays = [v.get('inference_delay', 0) for v in options]
                kwargs['inference_delay'] = torch.tensor(delays, dtype=torch.long, device=self.owner.device)
                prefixes = [v.get('prev_chunk_left_over') for v in options]
                if any(v is not None for v in prefixes):
                    config = self.owner.policy.config
                    reference = next(v for v in prefixes if v is not None)
                    padded = reference.new_zeros((count, config.chunk_size, reference.shape[-1]))
                    for i, value in enumerate(prefixes):
                        if value is not None:
                            length = min(len(value), config.chunk_size)
                            padded[i, :length] = value[:length]
                    kwargs['prev_chunk_left_over'] = padded
                else:
                    kwargs['prev_chunk_left_over'] = None
                if 'execution_horizon' in options[0]:
                    kwargs['execution_horizon'] = torch.tensor(
                        [v['execution_horizon'] for v in options], dtype=torch.long, device=self.owner.device)
        # Same lock as legacy direct inference / checkpoint switching. Only this
        # thread calls the shared network for session-owned contexts.
        with self.owner._model_lock, torch.inference_mode():
            previous_enabled = self.owner.rtc_config.enabled
            self.owner.rtc_config.enabled = group[0][0] == 'RTC'
            try:
                result = self.owner.policy.predict_action_chunk_raw_in_eval(group[0][1], **kwargs)
                outputs = split_output(result, count)
                if self.owner.device.type == 'cuda':
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(self.owner.device))
                    event.synchronize()
            finally:
                self.owner.rtc_config.enabled = previous_enabled
            self.calls += 1
            self.rows += count
            self.largest_batch = max(self.largest_batch, count)
            return outputs
