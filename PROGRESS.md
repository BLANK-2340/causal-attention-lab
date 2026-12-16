# Task-owned continuity

## December 16, 2026: publish complete new JSON files

Read current files, README, continuity, recent commits and open PRs (none).
The public head was 6dec9760e95638eb50bca4d8641ff81393773e61. A fresh clone
was blocked by certificate validation; no TLS protection was disabled. Instead,
used a separate local clone of the prior task checkout after its full tree
3da223433bfdd185ffe57dcf64dcd76a2e04e55d matched the public Git tree exactly.

CLI input inspection found the existing word/context and checkpoint validation
already present. A distinct output-boundary defect was reproduced: a write
interrupted after 20 characters left incomplete JSON at the final destination,
which subsequent exclusive writes refuse to replace. The new regression failed
against the old writer before the fix. The shared checkpoint/evidence writer
now publishes only complete closed bytes with an exclusive temporary sibling and
non-replacing hard link. No unsafe fallback or parent-directory creation.

Three new groups cover interrupted writes, exact canonical bytes, existing and
dangling destination links, regular/dangling/live temporary collisions, injected
sync/link failures, cleanup, nonfinite serialization and a competing destination.
All 11 warning-strict core and seven workbench groups passed locally, as did the
unchanged six-fit source-bound study check. Before publication require the same
tests from the committed archive, real train/load/generate/inspect/export CLI
checks, final diff and fresh head/count checks. Record actual publication/CI only
after observation. README states hard-link, trusted-directory and crash limits.

Archive CLI train/save/load/generate/inspect/export passed. A raw byte comparison
to the historical study initially differed; independent JSON comparison found
only Python metadata changed from recorded 3.12.14 to current 3.12.16 (NumPy
2.3.5 unchanged). Every other historical value is exactly equal. Two fresh
exports are byte-identical. Historical evidence was not modified to bless the
new runtime; the documented numeric/structure checker already permits version
metadata differences. No historical byte-repeatability claim across runtimes.

tiny_lm.py, inference math, training protocol, evidence bytes and core-source hash
are unchanged. This is persistence safety, not new model-quality/GPU evidence.
November remains 4/5 bounded complete after missing the December 1 deadline;
actual free CUDA compile/device numerical/sanitizer validation and subsequent
timing remain pending. GPU tools/device remain absent. December conformal scope
was accepted December 1, maintained and core-checked December 10; three November
public demos were core-checked December 15, not rerun today. No extra repository.
Next rotate to cpp-autograd tensor classification numerical boundaries; fix only
a reproducible useful issue, without repeating this audit or auxiliary quota work.

## Registration

Fourth November project: https://github.com/BLANK-2340/causal-attention-lab, public, created November 18, 2026 after checking exact name availability, owner BLANK-2340 (105676435) and visibility. Repository ID 1462709133. The initial CPU implementation is commit 7370e2c1cd923d0c999b1bb04c36f10d84cdaca8.

## November 18, second session

Added strict inference-only JSON checkpoints, generation/attention inspection CLI, source-bound six-run evidence and recomputation, four workbench test groups, pinned NumPy dependency, README architecture/protocol/results/limitations, separate MIT license and CI. The original core model file remains byte-for-byte unchanged. Its earlier module-docstring pending-documentation status is historical, superseded by this record.

Local acceptance: 11 warning-strict core groups and four workbench groups pass. Both trained model variants round-trip with exact weights, held-out metrics and generation. Parser rejects oversized, duplicate-key, invalid-schema/type/shape, nonfinite and damaged/checksum-mismatched data. Existing checkpoint output is refused without byte changes. The full six-run study reproduces the initial fixed-split evidence. CLI generation and inspection execute actual CPU inference. See README for measured results and source/licensing records.

Publication acceptance still requires final diff/clean-archive reruns and remote tree verification; remote CI status must be checked after publishing. This is a bounded educational synthetic LM implementation, not a competitive model. No hosted browser demo, natural-text evaluation, optimizer-state persistence or GPU validation is claimed. The first-three projects' required public demos were already verified November 17.

Next milestone after publication/CI verification: create/register the fifth NEW public CUDA-fusion project under BLANK-2340, checking exact owner/name availability. Implement independent CPU references and numerical/boundary tests plus one coherent fused-kernel benchmark harness with warmup, repetitions, correctness, compiler/hardware metadata and explicit timing scope. Actual CUDA compilation, GPU correctness and performance measurements require execution on compatible free hardware; otherwise mark them pending. Do not rebuild prior projects or repurpose an old repository. All-five completion remains outstanding until the fifth project and its exact runtime limitations are reported.
