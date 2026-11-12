"""Measured costs; projections are explicitly derived, never measurements."""
import platform
import subprocess
import time

import numpy as np
import torch


def clock_ms(fn, repeats, warmups=5):
    for _ in range(warmups):
        fn()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        values.append((time.perf_counter() - start) * 1000)
    return {'median_ms': float(np.median(values)), 'p95_ms': float(np.percentile(values, 95)),
            'runs': repeats, 'warmups': warmups}


def hardware():
    try:
        cpu = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        ram = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True))
    except (OSError, subprocess.CalledProcessError):
        cpu, ram = platform.processor(), None
    return {'platform': platform.platform(), 'cpu': cpu, 'ram_bytes': ram,
            'torch_version': torch.__version__, 'torch_threads': torch.get_num_threads(),
            'torch_interop_threads': torch.get_num_interop_threads(),
            'numpy_version': np.__version__, 'numpy_blas': str(np.show_config(mode='dicts'))}


def measure(enc_a, enc_b, query, texts, b_vectors, smoke=False, include_mps=True):
    repeats = 5 if smoke else 200
    result = {'hardware': hardware(), 'query_encoding_cpu': {
        'enc_a': clock_ms(lambda: enc_a.encode(query), repeats),
        'enc_b': clock_ms(lambda: enc_b.encode(query), repeats)},
        'smoke_reduced_budgets': smoke}
    sample_size = min(len(texts), 10 if smoke else 1000)
    check_size = min(len(texts), 10 if smoke else 200)
    # Documents must never receive the BGE query instruction.
    encoded = enc_b.base.encode_many(texts[:check_size], batch_size=64)
    cosine = np.sum(encoded * b_vectors[:check_size], axis=1)
    result['enc_b_reproduction'] = {'sample_size': check_size, 'min_cosine': float(cosine.min()),
                                    'mean_cosine': float(cosine.mean()),
                                    'pass': bool(np.all(cosine >= .999))}
    if not result['enc_b_reproduction']['pass']:
        raise ValueError('enc_b does not reproduce supplied corpus vectors at cosine >= .999')
    throughput = []
    devices = ['cpu']
    if include_mps and torch.backends.mps.is_available():
        devices.append('mps')
    for device in devices:
        enc_b.base.model.to(device)
        for batch in (1, 16, 64):
            enc_b.base.encode_many(texts[:min(batch, sample_size)], batch_size=batch)
            if device == 'mps':
                torch.mps.synchronize()
            start = time.perf_counter()
            enc_b.base.encode_many(texts[:sample_size], batch_size=batch)
            if device == 'mps':
                torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            throughput.append({'device': device, 'batch_size': batch, 'sample_size': sample_size,
                               'repeats': 1, 'seconds': elapsed, 'docs_per_second': sample_size/elapsed,
                               'projected_full_seconds': len(texts)*elapsed/sample_size})
    enc_b.base.model.to('cpu')
    result['corpus_reembedding'] = throughput
    result['document_sample'] = 'First rows in verified corpus embedding ID order; documents have no query prefix.'
    result['projection_note'] = 'Linear projection from sample; excludes loading, I/O and W fitting.'
    return result
