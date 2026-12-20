"""CUDA graphs of the decode passes of block-diffusion `generate`
(docs/decode_performance.md §4.6): a pass launches about 2,000 small kernels, which eager
PyTorch issues one by one from Python; a captured graph replays them in one launch"""
from typing import Callable, Dict, Hashable, Tuple

import torch


class CudaGraphs:
    """One CUDA graph per input shape of a decode pass whose inputs are static buffers and
    whose output is one tensor. `run(key, fn)` runs `fn` eagerly the first time `key` is
    seen, which is both the pass's result and the warm-up a capture needs, captures `fn`
    right after, and replays the graph on every later call. The result is always a copy
    the caller owns. The graphs share one memory pool: they never run concurrently and
    every output is copied out before the next replay, so a graph may reuse another one's
    memory"""

    def __init__(self):
        self.pool = torch.cuda.graph_pool_handle()
        self.warmup_stream = torch.cuda.Stream()
        self.graphs: Dict[Hashable, Tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}

    def run(self, key: Hashable, fn: Callable[[], torch.Tensor]) -> torch.Tensor:
        if key in self.graphs:
            graph, output = self.graphs[key]
            graph.replay()
            return output.clone()
        # The warm-up runs on a side stream, as a capture requires
        self.warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.warmup_stream):
            result = fn()
        torch.cuda.current_stream().wait_stream(self.warmup_stream)
        result = result.clone()
        graph = torch.cuda.CUDAGraph()
        # Other threads (the data loader's pin-memory thread) keep using CUDA meanwhile
        with torch.cuda.graph(graph, pool=self.pool, capture_error_mode="thread_local"):
            output = fn()
        self.graphs[key] = (graph, output)
        return result
