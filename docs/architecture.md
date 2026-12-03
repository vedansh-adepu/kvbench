# Architecture

High-level module view of `kvbench_core` (`src/`) and the CLI. Arrows show data
flow; each box names the source file that implements it. Planning outputs are
model results, not hardware measurements.

```mermaid
flowchart TD
  cli["CLI<br/>src/main.cpp (CLI11)<br/>budget · simulate · schedule · sweep · compare · graph · import-hf · calibrate"]
  config["Config loading &amp; validation<br/>src/planner_config.cpp, src/json.cpp<br/>schema v2 (v1 with warnings), strict units"]
  memory["Cache geometry<br/>src/memory.cpp<br/>checked uint64 bytes, MHA/GQA/MQA/MLA, sliding, quant metadata"]
  budget["Weights &amp; budget<br/>src/static_model.cpp, src/budget.cpp<br/>resident weights, overheads, whole-block pool, static worst case"]
  sched["Continuous-batching scheduler<br/>src/scheduling.cpp<br/>decode-first, FCFS chunked prefill, recompute preemption"]
  integ["Integration<br/>src/integration.cpp<br/>HF config import, vLLM startup-log parse &amp; compare"]
  out["Output<br/>src/output.cpp<br/>text · JSON · Markdown · CSV · Mermaid, JSONL events"]

  cli --> config
  cli --> integ
  integ -->|HF architecture| config
  config --> memory
  memory --> budget
  budget --> sched
  budget -->|predictions| integ
  budget --> out
  sched --> out
  integ --> out
```

| Box | Role |
| --- | --- |
| CLI | Parses commands/flags with CLI11, maps errors to exit code 2, writes reports. |
| Config | Parses JSON (nlohmann/json) into a validated `PlannerConfig`; migrates v1 files. |
| Cache geometry | Bytes per token/block and blocks per sequence with overflow-checked integer math. |
| Weights & budget | `utilization − weights − overheads` → KV pool → whole blocks; static prefill/decode worst case; optional `vllm_compat` reporting. |
| Scheduler | Steps arrivals through a block pool using the same geometry/budget functions; streams events. |
| Integration | `import-hf` maps a local HF `config.json`; `calibrate` compares predictions with a supplied vLLM log. |
| Output | Versioned results (`kvbench_result: 2`) with escaped labels in every format. |

See [model](model.md), [budget](budget.md), [static model](static-model.md),
[scheduler](scheduler.md) and [calibration](calibration.md) for the formulas.
