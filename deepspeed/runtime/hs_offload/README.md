# AshCache DeepSpeed runtime

This directory contains the AshCache hidden-state offload runtime.

Supported hidden-state codecs:

- `fp16`
- `qbi`
- `qbi_adaptive`
- `qbclerp`

The supported decode path is `rebuild`: a layer restores its past hidden states,
projects past K/V, and executes standard attention. The runtime retains the
asynchronous hidden restore, past-KV projection/prefetch, ZeRO weight
prefetch, resident K/V, CPU-Q, and GPU layer-stat integrations.

Key files:

- `config.py`: public runtime configuration.
- `codecs.py`, `qbi.py`, `qbclerp.py`: released codec implementations and schedules.
- `hidden_store.py`: hidden-state storage, append, restore, and profiling.
- `staging.py`: asynchronous GPU restore staging.
- `runtime.py`: decode orchestration and K/V rebuild.
- `zero_trace_adapter.py`: ZeRO parameter-trace integration used by prefetch experiments.
- `scripts/`: paper quality-evaluation entry points.
