from __future__ import annotations

import json

from deepspeed.runtime.hs_offload.profiler import HSProfiler


def test_profiler_dump_merges_existing_enriched_payload(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_PROFILE", "1")

    profile_path = tmp_path / "hs_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "sections": {},
                "counters": {},
                "values": {
                    "run_model_metrics": {"decode_latency_ms": 123.0},
                    "hs_runtime": {"decode_layer_work_submit_count": 7},
                },
            }
        ),
        encoding="utf-8",
    )

    profiler = HSProfiler()
    profiler.add_duration("Q_PROJ_CPU_WAIT", 0.125)
    profiler.add_counter("cpu_q_async_wait_count", 3)
    profiler.set_value("profiler_only", {"enabled": True})
    profiler.dump(str(profile_path))

    payload = json.loads(profile_path.read_text(encoding="utf-8"))

    assert payload["values"]["run_model_metrics"]["decode_latency_ms"] == 123.0
    assert payload["values"]["hs_runtime"]["decode_layer_work_submit_count"] == 7
    assert payload["values"]["profiler_only"]["enabled"] is True
    assert payload["counters"]["cpu_q_async_wait_count"] == 3.0
    assert payload["sections"]["Q_PROJ_CPU_WAIT"]["count"] == 1
    assert payload["sections"]["Q_PROJ_CPU_WAIT"]["total_s"] == 0.125
