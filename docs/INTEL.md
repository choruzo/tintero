# Experimental Intel SYCL backend

For the Arc Pro B50, see the [32K resident preset](qwen4/sycl-b50-32k.json),
[decode measurements](#b50-dense-projections-and-recurrent-decode)
and [prefill measurements](#b50-grouped-iq-loads-and-device-resident-mixer-outputs).
The [default resident preset](qwen4/sycl-b50-resident.json) keeps a
2,048-position context.

The initial target is the Intel Arc Pro B50. The hybrid Qwen4 engine uses SYCL
for dense, shared-expert and routed-expert matrix-vector products. The existing
Qwen4 reference model handles sparse position selection, routing and
stochastic sampling on the host. Standalone dense projections synchronize
with the host after each output chunk. Selected single-token kernels
write their results directly to host USM.

For greedy decoding without penalties or logit dumps, the GPU reduces
cached vocabulary projections to a score and token ID per tile. The host
resolves the final maximum, preferring the lowest ID on ties and rejecting
non-finite scores. At 248,320 Q6_K rows of width 2,048 and 64 MiB chunks
this returns 249 pairs (1,992 bytes) per step in place of 993,280 bytes of
logits. Cold or uncached output weights use the full projection.

On devices with FP16 and work-groups of at least 256, attention with
256-channel heads runs on the device when all four projections fit in
the cache and each fits in one chunk. The host indexer sends selected
positions for sparse attention. Each layer stores keys and values in FP16
and doubles its capacity as the sequence grows, starting at 16 positions.
At 2,048 tokens the 35B test model uses 40 MiB of KV memory across ten
layers, in addition to the weight cache. Reset releases the sequence's KV
storage. Other configurations use the host attention path.

For recurrent layers with 128 channels per head, the SYCL engine keeps the
delta state on the device. Layers with merged QKV/gate and beta/alpha
projections and a four-tap convolution can run the entire recurrent block
on the GPU. Only the input and final projection cross PCIe. This requires
the three matrices to fit together in the weight cache and each to fit in
one transfer chunk. Otherwise the host handles the convolution, decay,
normalization and gating around the device delta update.

The sequence owns the state and releases it on reset. The 30 recurrent
layers of the 35B test model use 60 MiB for delta matrices and about
7.5 MiB for convolution histories and parameters outside the weight cache.
Other head sizes and scalar reference mode use the host recurrence.

On the B50 with resident experts, prefill processes one causal sequence
in chunks of up to 256 prompt tokens. The first token primes the cache. Each
layer then projects a whole chunk before moving to the next layer. The
Q4_K, Q5_K, Q6_K and IQ4_XS kernels reuse each decoded weight across
tiles of up to 16 input vectors. On Battlemage G21 with large GRF
support, Q4_K, Q5_K and IQ4_XS instead share activations across
four output rows and weights across eight prompt tokens when both
dimensions are divisible by the tile size. On the same device, the
four-row Q8_0 projection uses up to 16 prompt vectors except for wide
mixers with 256-lane reductions. Those mixers, BF16 and F32 use up
to eight vectors. PLE hashes each
token against its own causal prefix and the history of earlier chunks.
On Linux the SYCL loader gives the kernel a random-access hint for
the mapped n-gram table. PLE projects all keys and values in a chunk
before applying the causal convolution. For a following chunk of at
least 16 tokens, the host can prepare one chunk of hashed embeddings
while the GPU works on later layers. The engine joins this task before
returning and checks both position and token IDs before reuse.
Each dot product has its own FP32 accumulator. The router
selects and weights experts independently per token. During prefill
the router and experts share one upload of the hidden vectors. For IQ3_XXS, IQ3_S,
IQ2_XXS, IQ2_XS, IQ2_S and IQ1_M matrices with up to 256 experts, the
host groups up to eight slots using the same expert and uploads the
groups once for the gate, up and down projections. A 32-lane subgroup
on the B50 can process four rows together with 256 registers per
hardware thread. The grouped IQ kernels load eight contiguous FP32
activations per lane, decode each eight-weight code once and store the
two or four adjacent output rows together after subgroup reduction.
Results go back to the original slots before the weighted sum in
router order. Attention, convolution and delta updates respect
causal order. Unsupported layers can fall back to individual projections.
Chunks of 128, 64, 32, 16, eight and four handle the tail. Up to three remaining
tokens and the token predicting the first output use the single-token
path. Cancellation and progress reporting occur between chunks. The
scalar reference, CPU device and nonresident modes continue to advance
one token at a time.

The engine supports serial text generation. Image inputs, LoRA, speculative
decoding, concurrent slots, Intel GPU telemetry and Inkling inference are outside
this first implementation.

## Linux build

Use CMake 3.24+, Intel oneAPI DPC++ (icpx), an Intel GPU compute runtime and a
Python environment with the packages in [docker/requirements.txt](../docker/requirements.txt).
From the repository root in a oneAPI shell, run

```sh
sycl-ls
cmake -S . -B build-intel -DCMAKE_CXX_COMPILER=icpx -DTINTERO_ENABLE_SYCL=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build-intel -j2
ctest --test-dir build-intel -V
```

The SYCL executables select the first visible Intel GPU. If more than one
is available, restrict visibility with `ONEAPI_DEVICE_SELECTOR` and check
the printed device name. A missing Intel GPU is an error. CPU execution
requires an explicit option. Use a separate build directory from HIP or CUDA.

CMake uses oneTBB 2021 or later when its package is visible. During
batched prefill the host uses up to six threads to normalize independent
residuals, look up PLE embeddings and rank sparse keys. The serial
fallback keeps the same
per-token reduction order. To test it, configure a separate build with
`-DCMAKE_DISABLE_FIND_PACKAGE_TBB=ON`.

### Optional B50 matrix check

The standalone check uses the experimental oneAPI `joint_matrix` extension.
Run it on the B50 in the oneAPI shell after the normal build.

```sh
icpx -O3 -std=c++20 -fsycl -DTINTERO_SYCL -Isrc tests/sycl_b50_matrix.cpp -o build-intel/b50-matrix-check
ONEAPI_DEVICE_SELECTOR=level_zero:gpu build-intel/b50-matrix-check
```

The four cases compare every output to a scalar host reference. FP16 uses
FP32 accumulation and tiles of 1×16×16 and 8×16×16 (M×N×K). Signed INT8
uses INT32 accumulation and tiles of 1×16×32 and 8×16×32. A pass establishes
that these operations work on the selected GPU. The Qwen4 projections still
decode packed IQ weights directly and use subgroup reductions. The check
does not measure XMX utilization during inference.

### XMX attention

The Qwen4 SYCL executable accepts `--xmx` on Intel GPUs that advertise
16-wide subgroups and FP16 4×16×16 matrix multiplication with FP32
accumulation. The build uses the experimental oneAPI matrix headers.
Tested compilers include icpx 2026.1 and 2026.2.1. Use a separate CPU test build.

```sh
cmake -S . -B build-intel -DTINTERO_SYCL_TEST_XMX=ON
cmake --build build-intel -j2
ONEAPI_DEVICE_SELECTOR=level_zero:gpu ctest --test-dir build-intel --output-on-failure
```

In grouped attention, four query heads share one tile from the value cache.
During prefill, a device advertising 8×16×16 FP16 matrix products can
share it across eight heads when the group size is divisible by eight.
Consecutive queries with the same number of complete tiles and the same
dense or sparse layout share a launch. Each query keeps its own causal
length, softmax and partial tail.
The kernel multiplies softmax probabilities by cached values in blocks of
16 positions and 16 channels. Each probability is split into its FP16
approximation and an FP16 residual. Both products accumulate in FP32.
For sparse attention the host scores 16 pools at a time, retaining the
FP16 rounding of pooled keys. On x86-64 hosts with AVX-512F, the
four-head, 128-channel indexer reuses a key across all four heads and
rounds each FP32 product before adding. The host appends pooled keys
in token order while the GPU projects Q, K and V. Each query ranks only
the pools complete at its own position.

Sparse prefill loads selected rows directly from the KV cache into
the XMX value tile with Intel's indexed `joint_matrix_apply`. Single-token
decode still gathers the rows into a compact buffer (2 MiB for 2,048
positions and two 256-channel KV heads). In the tiled decode path,
the subgroup scoring the first four query heads for a KV head also
writes the selected V rows into contiguous 16-column strips for XMX.
Each complete tile uses the original row order. The ordinary kernel handles
the final partial tile and groups whose query count per KV head is not
divisible by four. A 32-lane subgroup scores two keys across four query
heads starting at 16 positions during decode. Prompt batches use tiled
scoring from 256 positions and can share keys across eight query heads
when the group size permits.
On shutdown, `xmx_attention_calls` counts layer/token pairs using XMX.
`xmx_attention_launches` counts the actual value-product kernel launches.
Both can be zero for short prompts or uncached attention.

The optional test compares logits and greedy tokens against the scalar
engine, including the switch to sparse attention. It checks the number of
matrix launches as well. A single multiply in the standalone test did not
catch an incorrect multi-tile result with a 1×16×16 prototype on the B50.
The smoke test covers four and eight heads per KV head and a sparse budget
that leaves a partial tile.

## First model run

Use the [Qwen4 GGUF instructions](qwen4/README.md) to put both IQ3_XXS shards
in `models/`. Start with a short token sequence and keep the first shard's
original filename. The engine resolves subsequent shards from the split metadata.

```sh
build-intel/tintero-qwen4-sycl \
  --model models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --tokens 1,7,3 --gen 4 --max-context 2048 --cache-mib 8192
```

The CLI takes token IDs and emits greedy token IDs. To use the Python server
with the same model and its embedded tokenizer, try the [experimental preset](qwen4/sycl-b50.json).

```sh
python3 -m serve.server --engine tintero --config docs/qwen4/sycl-b50.json
```

The preset starts at 2,048 context tokens and an 8 GiB weight cache. These
are trial settings. The CLI default is 512 MiB. The cache holds compressed
matrix chunks of up to 64 MiB each and uses least-recently-used eviction.
Only selected expert slices are staged. By default the weight budget is capped at 75%
of reported device memory. It excludes runtime allocations, host copies and
KV state. Set `--cache-mib 0` to stream all matrices. On exit, the engine prints
cache hits, misses and byte counts. Staged bytes count buffers created on
cache misses, not measured PCIe traffic.

### Optional expert preload

The [resident preset](qwen4/sycl-b50-resident.json) disables thinking by default,
preloads the routed experts and enables XMX attention on the B50. Remove
`--xmx` from its arguments for devices without the required matrix shape.
Run it from the repository root with

```sh
python3 -m serve.server --engine tintero --config docs/qwen4/sycl-b50-resident.json
```

The [32K preset](qwen4/sycl-b50-32k.json) changes only the context limit
from 2,048 to 32,768 positions. The engine predicts the first output from
the final prompt position. Leave at least `generated_tokens - 1` positions
free for decoding. A request for 48 outputs can use 32,721 prompt tokens,
including the chat template.

```sh
python3 -m serve.server --engine tintero --config docs/qwen4/sycl-b50-32k.json
```

For the CLI, try `--preload-experts --cache-mib 13824` in place of
`--cache-mib 8192` on a dedicated 16 GiB B50 with the IQ3_XXS checkpoint.
This mode raises the budget ceiling to 87.5% of reported memory and reserves
space for all routed expert tensors in the main model. The remainder caches
dense projections. The command checks the budget and maximum allocation size
before copying tensors in file order. If allocation fails, omit
`--preload-experts` to return to on-demand loading.

With up to eight active experts, the preloaded path passes the selected IDs
as kernel arguments and processes all selected matrices in one launch per
projection. The gate and up projections share one input upload. SwiGLU
runs on the device, followed by a down projection per expert in the same
batch. The device accumulates the outputs in router order and sends back
one vector. This works with separate or fused gate/up tensors. When all four
shared-expert matrices are cached, that expert uses the same input upload
and contributes to the same output vector.
Larger selections and on-demand mode use the single-expert path.

The merged stream mixer also keeps both projections and the gating step
on the device when its two matrices are cached. It returns the mixed hidden
vector and the residual weights together. For a cached recurrent block,
the mixed vector stays on device and the host receives the projected
block output and the residual weights together. A cold or partially evicted chain
uses the ordinary per-projection path to populate the cache. Floating-point
rounding can differ slightly between these paths.

Preloading trades a longer startup for fewer random reads during decoding.
The embedding tables still use host file mappings. The 21.76 GB n-gram shard
supplies only selected rows per token, so page cache misses on that file can
still affect latency. Compare the first request with a repeat in the same
engine process and record the time to load the model separately.

## Numerical checks

The projection checker tests all 65,536 binary16 encodings against the host
decoder, including signed zeros and subnormals. It checks NaNs by class.
The SYCL device converts packed scales directly through `sycl::half`.

For one 2D tensor, pass its actual shard and name to the diagnostic.

```sh
build-intel/tintero-sycl-check models/model.gguf output.weight
```

It checks up to 64 rows against a scalar reference with a deterministic input.
The width limit is 1,048,576 elements. Non-finite results and absolute errors
above `1e-4 * (1 + abs(reference))` fail. Specialized kernels cover Q8_0,
Q4_K, Q5_K, Q6_K, IQ4_XS, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S.
The general kernel shares the Qwen4 scalar decoders for F32, F16, BF16,
Q5_0, Q2_K, Q3_K and IQ4_NL.
On GPUs advertising 32-wide subgroups, a decode subgroup can share
activations between two Q4_K, Q5_K or rank-256 Q8_0 rows, or four
IQ4_XS rows. Other heights use a single row per subgroup. Batched
Q8_0 retains a work-group reduction.
Wide single-matrix Q8_0 projections with at least 4,096 columns
and at most 512 rows use 256 work-items per row on supported GPUs.
Single F32 and BF16 matrices use the same work-group size with at least
2,048 columns and at most 256 rows.
Devices without 32-wide subgroups use work-group reductions throughout.

## Development without an Intel GPU

The [Intel SYCL workflow](../.github/workflows/intel.yml) builds both SYCL
executables with oneAPI DPC++ 2026.2 on Ubuntu 24.04. It runs the projection,
GGUF and Qwen4 tests on an OpenCL CPU using generated fixtures. It needs no
model download or GPU credentials. Level Zero execution, XMX attention and
the standalone matrix checks still require a compatible Intel GPU.

With a SYCL CPU runtime visible in `sycl-ls`, configure a separate build
with `-DTINTERO_SYCL_TEST_CPU=ON` in addition to the SYCL flags above.
This adds `--cpu` to CTest commands. Both executables also accept `--cpu`
for manual tests. The engine's `--scalar-reference` bypasses SYCL entirely
for matrix products and accumulates in double precision.

The Qwen4 smoke test generates two miniature mixed-quantization models, expands
their weights independently with Python's gguf package and compares greedy
tokens and logits against the expanded FP32 models. It exercises split files,
cache eviction, sparse attention and the server's StrataEngine protocol,
including cancellation and subsequent requests. A separate 129-token test
crosses KV growth and softmax boundaries, then checks the transition to
sparse selection against the scalar engine.

If `ocloc` is available during CPU test configuration, CTest also invokes
the Intel offline compiler for PCI ID `0xe212`. For versioned executables,
set `-DTINTERO_OCLOC=/absolute/path/to/ocloc`. This check requires the OpenCL
CPU runtime and SYCL image dumping. It validates compilation for Battlemage G21.

## Arc Pro B50 validation

Tested on an Intel Arc Pro B50 (8086:e212) with the Linux xe driver, oneAPI
2026.1.1 and the Level Zero runtime on a Ryzen 3 2200G. The GPU exposed a
16 GiB BAR. Both miniature models matched the scalar reference token IDs with
512 MiB, 1 MiB and zero cache. The largest absolute logit difference was
0.003841. The 18 projection formats also passed individually with 64 rows
and 2,048 columns. The CPU and GPU executions use separate build settings.

The platform negotiated PCIe 3.0 ×1 on the upstream bridge (01:00.0 on this
system). During transfers it sustained 0.83 GB/s to the GPU and 0.91 GB/s back
using 16 synchronous 64 MiB copies per direction from pinned host memory.
Check the upstream bridge under load before comparing results on another system.
A separate device allocation test wrote and verified a 12 GiB pattern.

To check the negotiated width, locate the CPU root port and the GPU's upstream
bridge with `lspci -t`. On this machine the two ends of the physical link are
`0000:00:01.1` and `0000:01:00.0`. The internal GPU endpoint reports a
different link. Check both ends while transferring data and compare with
the kernel's boot log.

```sh
for dev in 0000:00:01.1 0000:01:00.0; do
    grep . /sys/bus/pci/devices/"$dev"/{current,max}_link_{width,speed}
done
journalctl -k -b -g '01:00.0:.*available PCIe bandwidth'
```


### Qwen4-35B-A3B IQ3_XXS, 2,048-token context

The test used the ISTA GSQ-RCO IQ3_XXS first shard on a mechanical disk and
the Q8_0 n-gram shard on a SATA SSD. The engine received the five tokens for
`La capital de España es` and generated six tokens greedily, twice in the
same process. All four outputs had identical token IDs. Decode speed counts
the five steps after the first token. Engine setup and prompt time are separate.

| Mode | Engine setup | First prompt | First decode | Repeated prompt | Repeated decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| On demand, 8 GiB | 3.7 s | 110.3 s | 0.15 tok/s | 2.50 s | 4.24 tok/s |
| Preloaded, 13.5 GiB | 66.3 s | 16.0 s | 3.73 tok/s | 1.12 s | 4.30 tok/s |

The preloaded process used 13.31 GiB of resident VRAM after the first request.
It decoded a different code completion at 4.11 tok/s and a short chat at
4.08 tok/s. These are individual runs. The OS page cache was shared across
runs, so startup timings depend on which file pages were already cached.

To isolate storage, we read 16 mapped Q8_0 rows per input token for the same
32 tokens on each disk. With cold file pages the 512 reads took 26.05 s on the
HDD and 0.277 s on the SSD. Repeats took less than 1 ms on both. This measures
row retrieval alone. A symlink from the second shard name beside the main GGUF
to the n-gram file on the SSD is sufficient.

The resident preset also served two streaming chat completions over loopback.
After a 73 s server startup, the first answer was “Madrid” (22.5 s to first
content, including the initial dense weight uploads). The second prompt used
41 input tokens and generated 69 tokens in Spanish at a server-reported
4.4 tok/s. First content arrived after 8.7 s and the request took 24.4 s total.

### Resident expert batching on the B50

The same PCIe 3.0 ×1 system ran the resident preset with a 41-token chat
prompt (“Explica en español cómo se forma un arcoíris en unas 60 palabras.”),
thinking off and temperature zero. Each process generated 48 tokens four
times without prefix reuse. The table shows medians of the last three runs,
excluding startup and the first request. Decode counts 47 steps after the
first token. All twelve runs emitted the same token IDs.

| Implementation | Prompt time | Decode |
| --- | ---: | ---: |
| Single expert per projection (8605a804) | 7.59 s | 4.85 tok/s |
| Batched experts and device SwiGLU | 5.45 s | 6.47 tok/s |
| Also defer dense projection waits until readback | 5.05 s | 6.88 tok/s |

The final version improved median decode throughput by 42% on this prompt.
These measurements include CPU work and transfers. They do not predict
performance at other PCIe link widths or with a different CPU.

### Recurrent state and quantized projections

After enabling the integrated Vega as the primary display, we repeated the
same resident benchmark with GitLab stopped. The B50 still negotiated PCIe
3.0 ×1. We reran the previous executable as a control with the same BIOS
settings. The three builds produced identical token IDs across 12 runs.

| Implementation | Median warm prompt | Median warm decode |
| --- | ---: | ---: |
| Previous binary (f16e1af2) | 5.07 s | 6.88 tok/s |
| Device delta state and Q6_K block decoding | 4.81 s | 7.32 tok/s |
| Also use packed IQ4_XS lookups, unrolled blocks and 32-wide subgroups | 3.96 s | 8.99 tok/s |

The final build improved median warm decode by 31% and reduced prompt time
by 22% versus the control. Its three warm runs ranged from 8.988 to 9.002
tok/s. The first request after loading took 22.87 s for the prompt and
decoded at 7.74 tok/s. Greedy token agreement on this prompt does not
guarantee bit-identical logits when parallel reductions change summation order.

### Cached stream mixers and shared experts

Run the benchmark from the repository root with the Python serving dependencies
installed and the oneAPI environment active. Use `--exe` to compare a previous
build with the same model and configuration.

```sh
ONEAPI_DEVICE_SELECTOR=level_zero:gpu OPENBLAS_NUM_THREADS=1 \
    python3 -m tools.sycl_decode_bench
```

The benchmark prints the greedy token IDs, checks each repetition against the
first request and rejects prefix reuse. The medians exclude model loading
and the first request. For 48 output tokens, decode speed uses the 47 timed
steps after the first token. The defaults use 41 input tokens with the
resident preset and the tokenizer from the test checkpoint.

The PRIME A320M-K ran BIOS 6265 with the integrated Vega as primary display
and GitLab stopped. The B50 negotiated PCIe 3.0 ×1. The previous binary was
retested on this configuration because the earlier 8.99 tok/s measurement
predates the BIOS change.

| Implementation | Median warm prompt | Median warm decode |
| --- | ---: | ---: |
| Previous binary (4cc1ed86) | 3.96 s | 8.99 tok/s |
| Wide Q8_0, cached mixers and device expert accumulation | 3.42 s | 10.21 tok/s |
| Also reuse the input for the cached shared expert | 3.27 s | 10.61 tok/s |

The final build decoded at 10.636, 10.610 and 10.591 tok/s in the three
warm runs. Its first request after loading took 20.26 s for the prompt
and decoded at 8.37 tok/s. Results apply to this short prompt and context.
All twelve requests across the three builds produced the same 48 tokens.
The control ranged from 8.994 to 9.564 tok/s. The median throughput gain
was 18% and median prompt time fell by 17%.

### Device recurrent blocks

Using the same BIOS, resident preset and 41-input/48-output benchmark,
keeping all 30 recurrent blocks on the GPU raised median warm decode
from 10.61 tok/s (76c5a8f7) to 11.39 tok/s. The three warm runs measured
11.130, 11.387 and 11.386 tok/s with median prompt time 3.09 s.
The first request took 19.98 s for the prompt and decoded at 8.88 tok/s.
All four requests reproduced the previous build's 48 greedy token IDs.

### Q5_K block decoding

The Q5_K projection now reads the block's two half scales and each lane's
high bits once for eight groups of 32 columns. This checkpoint uses Q5_K
in 14 of 30 merged recurrent input projections and 16 of 30 recurrent
output projections.

On the same resident benchmark the warm runs measured 13.293, 13.287 and
12.869 tok/s. Median prompt time was 2.50 s and median decode improved
by 17% over ef9a88a6. The first request took 19.60 s for the prompt and
decoded at 10.14 tok/s. All four generated token sequences matched the
previous benchmark.

### Attention and device KV cache

The B50 ran the same short test and a 256-token context test with 48
greedy output tokens each. To reproduce the longer input, add
`--pad-to 256` to `python3 -m tools.sycl_decode_bench`. The padding
is a synthetic prefix of 215 token IDs before the original chat template.
Each request starts a new sequence. The measurements below are medians
of three warm requests per case.

| Implementation | Input tokens | Prompt time | Decode |
| --- | ---: | ---: | ---: |
| Host attention (cd6dd2aa) | 41 | 2.50 s | 13.29 tok/s |
| Device attention | 41 | 2.47 s | 14.21 tok/s |
| Host attention (cd6dd2aa) | 256 | 18.54 s | 10.08 tok/s |
| Device attention | 256 | 15.50 s | 13.95 tok/s |

With device attention the three warm decode samples were 14.252, 14.213
and 14.205 tok/s for the short input and 12.906, 13.950 and 13.966 tok/s
for the longer one. The short input ran first and warmed the model for
the longer input. The first cold short request took 18.81 s for the
prompt and decoded at 11.10 tok/s. All seven requests matched the
corresponding host-attention token IDs. The 129-token miniature test
on the B50 had maximum absolute logit error 0.000273.

### Cached greedy selection

With the same Q6_K output head and resident preset, the short-input warm
decode samples were 14.573, 14.555 and 14.916 tok/s. The median was
14.57 tok/s with 2.45 s for the prompt, up from 14.21 tok/s on 47d78f8e.
The cold request after model loading took 19.44 s for the prompt and
decoded at 11.47 tok/s. Temperature, penalties and logit dumps affect
which path runs. The smoke test checks ties across tiles and verifies
that a presence penalty still changes the selected IDs.

The three 256-token requests measured 13.523, 14.686 and 14.690 tok/s
with a median prompt time of 15.04 s. All seven requests matched the
corresponding 48 token IDs from the device-attention run. Two-second
samples of the engine's DRM counters reached 13.39 GiB of resident VRAM.
The upstream port reported 8 GT/s ×1 throughout sampling. A separate
llama-server process appeared in six of 75 samples, including during
the benchmark. Treat small throughput differences as indicative.

### Ryzen 9 9900X and PCIe 5.0 ×8

On 16 December 2026 we repeated the resident benchmark on an ASUS ProArt
X870E-CREATOR WIFI (BIOS 2402) with 32 GiB of RAM and both GGUF shards
on NVMe. The executable from e1522d10 matched the original 2200G binary
byte for byte. Level Zero selected the Arc Pro B50 with the xe driver and
a 16 GiB BAR.

The CPU root port `0000:00:01.3` and Intel upstream bridge `0000:05:00.0`
both reported 32 GT/s ×8 before the run and in all 159 samples taken at
half-second intervals. The internal endpoint `0000:07:00.0` reported
2.5 GT/s ×1. Use the upstream link for the host connection. Five runs of
the same pinned-memory transfer test (16 copies of 64 MiB per direction)
gave medians of 28.56 GB/s to the B50 and 28.89 GB/s back to the host.

| Input tokens | Platform | Median warm prompt | Median warm decode |
| ---: | --- | ---: | ---: |
| 41 | 2200G, PCIe 3.0 ×1 | 2.45 s | 14.57 tok/s |
| 41 | 9900X, PCIe 5.0 ×8 | 2.10 s | 16.69 tok/s |
| 256 | 2200G, PCIe 3.0 ×1 | 15.04 s | 14.69 tok/s |
| 256 | 9900X, PCIe 5.0 ×8 | 13.28 s | 16.21 tok/s |

One short warm-up preceded three short and three padded requests in the
same process. Each generated 48 greedy tokens without prefix reuse. All
seven sequences matched their 2200G counterparts. The first 41-token prompt
after model loading took 5.40 s and decoded at 16.45 tok/s. Warm decode
samples were 16.736, 16.694 and 16.645 tok/s for 41 input tokens and
16.207, 16.248 and 16.198 tok/s for 256. Peak sampled resident VRAM was
13.39 GiB.

The 14.6% and 10.4% warm decode gains measure the platform change as a whole.
CPU, memory, storage and PCIe changed together. The resident preset keeps
expert weights and much of the inference state on the B50, so the transfer
benchmark by itself is a poor predictor of decode speed.

### Intel compute runtime update on the 9900X

On the same host we upgraded seven packages together on 16 December 2026.
The Level Zero GPU driver and OpenCL runtime moved from 26.31.39395.14 to
26.44.40734.11, the Level Zero loader and headers from 1.32.0 to 1.34.0,
IGC and its OpenCL frontend from 2.40.13 to 2.43.10, and GMM from 22.10.1
to 22.10.2. Linux, the xe kernel driver, firmware and the 70 W power cap
stayed unchanged.

We reused the e1522d10 executable and the resident preset above. A fresh
control run preceded the upgrade. Each of two processes after the upgrade
ran one warm-up, three short requests and three padded requests. The last
column pools the six warm samples for each input length.

| Input tokens | Original reference | Fresh control | Updated run 1 | Updated run 2 | Updated median |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 16.69 | 16.71 | 19.25 | 18.92 | 19.07 tok/s |
| 256 | 16.21 | 16.28 | 18.69 | 18.53 | 18.61 tok/s |

Median warm prompt time fell from 2.099 s to 1.983 s for 41 tokens and
from 13.251 s to 12.565 s for 256. The 14 post-upgrade generations all
matched the corresponding 48 greedy token IDs. These results measure the
seven packages together. They cannot isolate the effect of any one library.

During the two updated runs, the engine used the B50 at `0000:07:00.0`.
Peak sampled resident VRAM was 13.39 GiB. The package reached 66 °C and
VRAM reached 62 °C. Of 258 half-second samples with an active engine, 252
reported `pl2` and six reported `none`. Neither `reason_thermal` nor
`reason_prochot` was asserted. The xe boot warning about the thermal mailbox
coexisted with working temperature sensors.

### IQ2 expert projections on the B50

For IQ2_XS and IQ2_XXS, each of 32 lanes now reads eight adjacent values
in a 256-weight block. This lets a single lane reuse the grid index and
sign bits. In an isolated test with eight experts from the two GGUF shards,
the median time per projection fell by roughly 6–9% at widths 512 and
2,048. IQ2_S, IQ3_S and IQ3_XXS slowed down with this layout alone, so that
build kept the strided mapping. Grouping four or eight rows per work-group also failed
to improve these IQ3 measurements.

With the updated runtime, two consecutive runs using matching compiler
options measured the following warm medians. Each cell represents three
generations after warm-up.

| Input tokens | Original mapping | Adjacent IQ2_XS and IQ2_XXS | Decode gain |
| ---: | ---: | ---: | ---: |
| 41 | 18.90 tok/s | 19.46 tok/s | 2.9% |
| 256 | 18.51 tok/s | 19.07 tok/s | 3.0% |

The changed accumulation order can affect FP32 rounding. All seven greedy
sequences in this comparison matched the original IDs. Other prompts can
still diverge, especially when competing logits are close.

A clean Release build with the new mapping passed all three SYCL tests
and matched the same seven sequences. Its three warm runs per prompt gave
medians of 19.65 tok/s for 41 input tokens and 19.19 tok/s for 256.
Median prompt times were 1.920 s and 12.178 s respectively.

### Native scale conversion and XMX attention on the B50

On 16 December 2026 we reran the resident Qwen4-35B-A3B IQ3_XXS preset
on the 9900X with compute runtime 26.44.40734.11. The control used de472ac8.
The next two columns use a single new executable with XMX off and on.
For the 48-token requests we report the median of three warm generations.
The 512-token check used a different prompt and one generation per mode.
Decode timing excludes the first token.

| Input / generated tokens | Control | Native scales | Native scales + XMX |
| ---: | ---: | ---: | ---: |
| 41 / 48 | 19.97 tok/s | 21.35 tok/s | 21.80 tok/s |
| 256 / 48 | 19.40 tok/s | 20.90 tok/s | 21.49 tok/s |
| 62 / 512 | 19.05 tok/s | 20.96 tok/s | 21.52 tok/s |

All seven short generations and the 512-token output matched the
corresponding control IDs. The 512-token run dispatched 5,580 XMX attention
kernels. Its measured gain was 12.9% over the control and 2.7% over the
same binary without XMX. These single-run differences include clock and
temperature variation. Other prompts can produce different greedy tokens
because the matrix path changes the order and precision of accumulation.
The card energy counter averaged about 70 W under load with the original
power settings.

To compare the two paths with repeated generations, run the following
from the repository root in the oneAPI Python environment.

```sh
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
python3 -m tools.sycl_decode_bench --no-xmx
python3 -m tools.sycl_decode_bench
python3 -m tools.sycl_decode_bench --pad-to 256
python3 -m tools.sycl_decode_bench --tokens 512 --runs 1 \
  --prompt 'Escribe una lista numerada del 1 al 500 con una fruta o verdura en cada línea. Se admiten repeticiones. Empieza por el número 1.'
```

### Packed IQ expert projections on the B50

For the next comparison on 16 December, the 9900X host was running Ubuntu
26.04.1, Linux 7.0.0-48 and icpx 2026.2.1 with the same B50 compute driver.
We reran the installed 6bb94f81 binary under the current runtime. All runs
used the resident preset, XMX attention, both original GGUF shards and the
factory power limit. Each median excludes one warm-up and uses three fresh
requests. For the long prompt above, replace `--runs 1` with `--runs 3`.

In a separate instrumented build we summed SYCL command start-to-end times
over 16 decode steps following 20 input tokens. Per step, 66 IQ3_S projections
took 8.81 ms, 22 IQ2_S took 2.79 ms, ten IQ3_XXS took 1.86 ms and two IQ1_M
took 1.49 ms. The two Q8_0 stream mixer projections across 80 mixers took
5.85 ms. Profiling adds overhead, so throughput below uses ordinary queues.

Each lane now decodes eight consecutive weights from one block. The kernel
reuses scales, grid indices and signs, applies four signs at a time to packed
bytes and performs the dot product in FP32. IQ1_M uses signed grid bytes
and its separate offset. The stored weights and weight cache are unchanged.
Comparing eight real experts per available format and width against the
previous mapping gave a maximum absolute projection difference of 6.26e-7.
The reduction order changed for four formats, so other prompts can diverge.

| Projection implementation | 41 in / 48 out | 62 in / 512 out |
| --- | ---: | ---: |
| 6bb94f81 control | 21.900 tok/s | 21.284 tok/s |
| Packed IQ3_S, IQ3_XXS and IQ2_S | 27.626 tok/s | 27.126 tok/s |
| Also pack IQ1_M, IQ2_XS and IQ2_XXS | 29.999 tok/s | 29.473 tok/s |

The six-format build measured 29.473, 29.460 and 29.505 tok/s over 511
timed steps per request. Median prompt time for 41 tokens fell from
1,714.67 to 1,208.19 ms. Both prompts matched the archived XMX token IDs
on every run, including warm-up.

### Dense dispatch and XXS loads

For a single matrix, the host now resolves the selected expert offset and
launches a one-dimensional kernel. This also covers the common dense case.
The Q4_K, Q5_K and Q8_0 loops unroll four blocks at a time. The specialized
dense kernels use the same binary16 conversion as the IQ kernels. Two
16-bit loads read the packed scale and signs in IQ2_XXS and IQ3_XXS, even
when the word begins two bytes past a four-byte boundary.

We repeated the same three warm generations per case, including the
synthetic 256-token input. The baseline and final results use the 6bb94f81
control and the new build respectively. Times before the slash are median
prompt milliseconds and rates after the slash are median decode tokens/s.

| Input / output | Control | Packed IQ (1cd20847) | Packed IQ + dense dispatch and XXS loads |
| --- | ---: | ---: | ---: |
| 41 / 48 | 1714.67 / 21.900 | 1208.19 / 29.999 | 940.65 / 36.947 |
| 256 / 48 | 10856.90 / 21.426 | 7607.87 / 29.661 | 5970.51 / 36.135 |
| 62 / 512 | 2653.53 / 21.284 | 1845.81 / 29.473 | 1441.89 / 36.243 |

The 512-token runs measured 36.356, 36.224 and 36.243 tok/s, a median gain
of 70.3% over the fresh control. All twelve requests reproduced the archived
token IDs. Peak sampled resident memory on the xe device at 0000:07:00.0
was 13.43 GiB. The profile now puts IQ3_S at 2.39 ms per step and the Q8_0
mixer pair at 3.25 ms. The Q6_K vocabulary projection took 3.27 ms.

A separate full-logit test used `--tokens 1,7,3,5,7,1,7,3,1,2,3,4,5,6,7,8,9,10,11,12`
and `--gen 32` with `TINTERO_QWEN4_DUMP_LOGITS` set. All 32 argmax IDs agreed
with the control. Across 7,946,240 logits, the maximum absolute difference
was 0.000282 (rounded up) and the RMS difference was 0.0000293. The two
optimized builds produced identical logit dumps. The CPU suite passed all
three tests, the B50 suite passed all four including XMX, and both shapes
of the standalone FP16 and INT8 matrix checks passed.

### Q6_K scale loads

The output head still reads the original 210-byte Q6_K blocks. For each
half block, two unaligned word loads fetch all eight signed scales. Lanes
select the byte for their 16-column group. This leaves both the order of
accumulation and the cache size unchanged.

In two isolated sweeps of a 39,945-row chunk from `output.weight`, median
time fell from 669 and 671 µs to 423 and 449 µs. Every FP32 output matched
bit for bit. An experimental 256-byte layout with precomputed FP32 scales
took 440 and 448 µs and used more memory. It was discarded. Flattening the
eight expert routes also showed inconsistent gains across IQ formats.

| Input / output | 91421b4b | Paired Q6_K scale loads | Median prompt |
| --- | ---: | ---: | ---: |
| 41 / 48 | 36.947 tok/s | 39.121 tok/s | 932.91 ms |
| 256 / 48 | 36.135 tok/s | 38.298 tok/s | 5926.25 ms |
| 62 / 512 | 36.243 tok/s | 38.208 tok/s | 1433.19 ms |

Warm long runs measured 38.359, 38.208 and 38.126 tok/s. All three prompts
matched their reference IDs on warm-up and all three repetitions. The
32-step logit dump was byte-identical to 91421b4b. Peak sampled resident
memory was 13.43 GiB.

With XMX disabled on 91421b4b, the 41-token prompt gave 37.525 tok/s and
the 512-token generation gave 35.060 tok/s. The corresponding XMX rates
were 36.947 and 36.243. The preset retains XMX for sustained generation.
The expert projections use packed integer decoding and FP32 arithmetic.

### XMX experiment on routed IQ3_S weights

We compared direct IQ decoding with an isolated XMX projection using the
first eight experts in `blk.7.ffn_gate_exps.weight`. The projection has
2,048 inputs and 4,096 outputs. The XMX prototype expanded and transposed
the weights before timing. Each repetition reused the same weights and
input. These are warm kernel timings, excluding conversion, upload and
routing. They favor the expanded layout compared with real decoding.

For one vector, FP16 1×16×16 tiles with FP32 accumulation took 20.5–31.2 µs
in two sweeps. Against a double-precision dot product with the original
decoded weights, 1,775 of 4,096 outputs exceeded the projection checker's
tolerance. Splitting both operands into a leading FP16 value and an FP16
residual and accumulating all four products reduced maximum absolute error
from 0.0006925 to 0.00000164. It took 145.6–146.2 µs, versus about 31 µs
for direct packed IQ3_S. The two FP16 weight planes also require 32 MiB
for this slice alone, compared with 3.44 MiB in GGUF. Four-row tiles with
duplicate inputs still took 147–148 µs with residuals. We retained the
packed expert path and kept XMX for grouped attention.

### Q4_K, Q5_K, IQ4_XS and wide floating-point projections

Q4_K and Q5_K now load the 12-byte scale and minimum field as three words.
IQ4_XS uses a 16-entry table. An isolated comparison across the tested
dense shapes produced byte-identical projections. The next change splits
wide F32 and BF16 projections over 256 work-items per row, including the
router and recurrent controls. Unrolling the original 32-lane loop alone
and fusing the shared expert's scalar gate with its activation did not
produce consistent gains. The preset and the GGUF shards are unchanged.

| Input / output | 5f43fc14 | New Q4_K, Q5_K and IQ4_XS | Also split F32 and BF16 | Final prompt |
| --- | ---: | ---: | ---: | ---: |
| 41 / 48 | 39.121 tok/s | 39.891 tok/s | 41.694 tok/s | 870.50 ms |
| 256 / 48 | 38.298 tok/s | 39.554 tok/s | 41.325 tok/s | 5444.55 ms |
| 62 / 512 | 38.208 tok/s | 39.383 tok/s | 41.360 tok/s | 1311.07 ms |

With the resident preset and XMX, the three warm long runs measured
41.424, 41.360 and 41.303 tok/s. That median is 94.3% above the 21.284
tok/s fresh baseline. Peak sampled VRAM was 13.43 GiB. Each of the twelve
requests matched the archived IDs, including the three warm-ups.
The wider reduction changes the order of addition. In the 32-step
full-logit comparison against 6bb94f81 the maximum absolute difference
was 0.000377, RMS was 0.0000284, and all argmax IDs agreed.

Three additional prompts requested a Python queue, a comparison of
photosynthesis and respiration, and a Madrid walking itinerary. All
384 greedy IDs matched the original executable. The SYCL CPU suite
passed 3/3 tests and the B50 suite passed 4/4 including XMX. Both 2,049
column F32 and BF16 cases exercise a partial final stride.

A separate 512-token check on the installed executable measured 41.336
tok/s and reproduced all IDs, with 5,580 XMX attention dispatches.
During the 24 half-second samples with over 14,000,000 KiB resident, the
card averaged 69.98 W from its energy counter. Package and VRAM temperatures
peaked at 64 °C and 62 °C. Both upstream ports reported 32 GT/s ×8. The
driver reported `pl2` in 23 samples, with no thermal or PROCHOT flags.
The board retained its 70 W limit.

In the final event profile, the two Q8_0 stream mixer projections cost
3.22 ms per step, IQ3_S experts 2.39 ms and the Q6_K vocabulary projection
2.16 ms. These measurements identify remaining work. Power limiting during
this run does not establish a maximum token rate for the hardware.

As a final compiler control, we rebuilt the unmodified 6bb94f81 sources
with the same icpx 2026.2.1 Release settings as dba1d5eb. The 512-token
warm runs measured 21.303, 21.266 and 21.240 tok/s. All IDs matched.
The gain with a common compiler was 94.5% (21.266 to 41.360 tok/s).

### Resident prefill and sparse XMX on the B50

We compared 50e81a95 against a saved copy of the installed 6a2a35a7
executable on the same B50, with icpx 2026.2.1, the original split
IQ3_XXS GGUF, 13,824 MiB of cache, preloaded experts, XMX, greedy decoding
and thinking disabled. The board stayed at its factory 70 W setting.
Measurements and experimental programs are in
`benchmarks/b50-context-6a2a35a7/` on the Intel host. The original
executables and source snapshot are also there.

For the 2,048-token preset the table reports medians of three timed
requests after one warm-up. Decode excludes the first generated token.
Prompt time includes predicting that token. The 41-token control comes
from the preceding measurement series. The other controls were rerun.

| Input / output | Control prompt | New prompt | Control decode | New decode |
| --- | ---: | ---: | ---: | ---: |
| 41 / 48 | 870.50 ms | 502.21 ms | 41.694 tok/s | 41.721 tok/s |
| 256 / 48 | 5,419.89 ms | 2,586.61 ms | 41.477 tok/s | 41.799 tok/s |
| 62 / 512 | 1,324.53 ms | 679.61 ms | 41.082 tok/s | 41.311 tok/s |

All archived IDs matched, including the warm-ups. The 512-token runs
measured 41.448, 41.311 and 41.263 tok/s. The small decode difference is
within the variation between runs. Prefill throughput for 256 tokens
improved from 47.23 to 98.97 tok/s. The three additional 128-token
prompts also reproduced the control IDs.

The first version batched just mixers and recurrent projections and
took 3.286 s for 256 tokens. Batching the router, shared experts and
routed projections brought this to 2.938 s. Batching attention and
indexer projections brought it to 2.600 s. Keeping the small routing
arguments for single-token decode recovered the throughput lost when
passing 64 expert indices per token. In a separate batch-size sweep,
four, eight and sixteen inputs took 2.875, 2.582 and 2.581 s respectively.
That sweep used an experimental recurrent kernel retaining a whole row
in registers across tokens. We kept eight inputs and the existing
ordered delta updates, which gave essentially the same prompt time.

On this model, pools contain four keys and the budget is 512 pools.
Sparse selection starts at position 2,052 counting from one. In a
single-pass comparison with 2,048 input tokens and 48 outputs, decode
measured 28.43 tok/s in the control, 29.18 with tiled indexer scores
and 37.69 with sparse XMX as well. Splitting the value product across
more subgroups gave no clear gain. Sharing keys across four queries
improved the score kernel without requiring a second reduction.

The short 20-input, 32-output check reproduced all 7,946,240 FP32 logits
bit for bit. On the padded 2,048-token prompt, 48 full vocabulary
projections had maximum absolute error 0.001639 and RMS error 0.0000442
against the control. All argmax IDs agreed. XMX dispatched 20,800
times in this test. The sparse matrix path changes the summation order
and rounds the probability residual to FP16, so other prompts can differ.
The SYCL CPU tests passed 3/3, GPU tests passed 4/4 including XMX, and
the four standalone FP16 and INT8 matrix tests passed.

#### Longer inputs

We changed the context limit only for these measurements. The benchmark
prepends the same tokenized Spanish sentence used for the 256-token
test. It checks that no prefix was reused. The controls through 4,096
tokens are individual requests after a 41-token warm-up in an 8,192
token window. We discarded an overlapping 4,096-token timing and repeated
the control with exclusive GPU access. All subsequent B50 jobs used a
common lock. The candidate results below use one, two and three requests
respectively and give the median for repeated runs. Every request
reproduced the 48 control IDs at its input length.

| Input | Control prompt | New prompt | New prefill | Control decode | New decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 21.882 s | 10.246 s | 99.94 tok/s | 39.73 tok/s | 40.12 tok/s |
| 2,048 | 44.555 s | 20.701 s | 98.93 tok/s | 28.43 tok/s | 39.04 tok/s |
| 4,096 | 114.173 s | 42.989 s | 95.28 tok/s | 27.04 tok/s | 38.76 tok/s |

The three 4,096-token requests took 42.989, 42.997 and 42.969 s and
decoded at 38.802, 38.713 and 38.762 tok/s. The engine reported 521
weight-cache misses and 1,907,236,864 staged bytes across the complete
candidate series. These figures matched the control after the sparse
indexer projections entered the cache.

For independent repetitions with a full-length warm-up, run the following
from the repository root in the SYCL environment. The extra space in the
last window accommodates the output and leaves the preset unchanged.

```sh
.venv/bin/python -m tools.sycl_decode_bench --max-context 8192 --pad-to 2048
.venv/bin/python -m tools.sycl_decode_bench --max-context 8192 --pad-to 4096
.venv/bin/python -m tools.sycl_decode_bench --max-context 8448 --pad-to 8192 --runs 1
```

At 8,192 input tokens the warm-up took 88.227 s and decoded at 38.428
tok/s. The timed request took 88.153 s (92.93 input tok/s) and decoded
at 38.394 tok/s. These requests matched each other on all 48 output IDs.
There is no previous-binary control at this length. Peak sampled process
residency was 13.80 GiB. These padded inputs measure throughput and cache
growth. They do not measure long-range retrieval quality.

On the installed binary with XMX disabled, a full 2,048-token warm-up
followed by one timed request took 24.136 s for the timed prompt and
decoded at 30.525 tok/s. Both reproduced the control IDs. The resident
preset keeps XMX enabled.

#### Installed executable and remaining limits

An independent 512-token generation on the installed executable reproduced
all 512 archived IDs at 41.322 tok/s and dispatched 5,580 XMX calls.
The 25 samples with over 14,000,000 KiB resident showed a peak of
13.46 GiB, mean board power of 70.07 W from the energy counter and
peak package and memory temperatures of 67 °C and 68 °C. Both upstream
ports reported 32 GT/s ×8. The driver reported PL2 in 24 samples and
no thermal or PROCHOT events. No power settings were changed.

An isolated SYCL read test streamed through 512 MiB of device memory,
summing 16-byte vectors into one result per work-item. With 262,144
work-items the median input rate across 40 profiled kernels was
244.83 GB/s. The 1,886,265,344 bytes of cached matrices and 378,404,864
bytes of selected expert slices per short decode step correspond to
about 93.6 GB/s of logical weights at 41.311 tok/s. This estimate
excludes KV, recurrent state, activations and other traffic. Caching
can also change the number of bytes read from VRAM. Weight decoding,
data reuse and kernel launches still warrant investigation. The absolute
token-rate ceiling remains unknown.

We also tested a Q8_0 layout grouping eight signed bytes per lane with
a separate FP16 scale plane. Cycling through 16 matrices reduced the
8,192 × 260 mixer projection from 22.24 to 19.18 µs and the 256 × 8,192
projection from 18.01 to 17.19 µs. Repeating a single matrix slowed both
projections. A full-engine prototype kept a second layout for decode,
using about 343 MiB of additional device storage. The 41-token and
512-output cases measured 41.699 and 41.359 tok/s with matching IDs.
The maximum absolute difference in the short logit dump was 0.000376.
The sustained difference of 0.048 tok/s was smaller than the spread of
the original runs. We discarded the extra layout.

### B50 prefill in a 32,768-position window

We compared the installed executable at `275aa68d` with the same two
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS shards, 13,824 MiB of cache, preloaded
experts, greedy decoding, thinking disabled and XMX enabled. The B50
ran at factory settings with oneAPI 2026.2.1 and Level Zero. The Intel
workspace contains the control binaries, scripts, logs, prototypes and
token IDs in `benchmarks/b50-32k-275aa68d/`. All GPU jobs used one lock.

#### Profile and experiments

On the control, host timings around the synchronous stages of a
3,072-token request gave the following breakdown after sparse selection
started. The sample covers three 256-token intervals ending at
positions 2,305, 2,561 and 2,817. These times
include host work, submissions and waits.

| Stage | ms/input token | Share |
| --- | ---: | ---: |
| MoE | 4.938 | 45.7% |
| Attention | 2.128 | 19.7% |
| Recurrent blocks | 2.092 | 19.3% |
| Stream mixers | 1.395 | 12.9% |
| Residuals and PLE | 0.261 | 2.4% |

In a prompt chunk of eight tokens the 64 routes visited roughly 30
different experts per layer. Single warm requests with a common prompt
show the effect of reusing the packed weight codes. The last row also
includes faster pool ranking above 2,051 positions.

| Prefill variant | 1,024 tokens | 3,072 tokens |
| --- | ---: | ---: |
| Batched XMX value product | 10.220 s | 31.445 s |
| Also using XMX for Q × K | 10.151 s | 31.476 s |
| Reuse IQ weights across pairs | 8.962 s | 27.898 s |
| Reuse IQ weights across up to four routes | 8.552 s | 26.644 s |

All these runs matched the 48 reference IDs per length. Gathering K
and splitting Q into FP16 and residual planes gave no consistent benefit.
We kept FP32 scores and XMX for the value product. On a 2,048-token
prompt with 48 outputs, 20,800 logical XMX operations took 4,340 launches.
The short and sparse checks against the control produced byte-identical
dumps of 32 and 48 full FP32 vocabulary projections respectively
(19,865,600 logits total).

We also tried XMX INT8 8×16×32 products with three signed residual
planes for eight synthetic inputs and the original Q8_0 blocks. Timings
are medians of nine batches of 40 kernels after three warm-ups. These
optimistic numbers exclude transposition and input packing.

| Layer 0 matrix | Packed FP32 accumulation | INT8 XMX + FP32 scales |
| --- | ---: | ---: |
| hc_attn_down_inject | 37.85 µs | 69.18 µs |
| hc_attn_up | 26.98 µs | 4.95 µs |
| ffn_gate_shexp | 13.79 µs | 18.07 µs |

With only one plane all three matrices exceeded the projection tolerance
of `1e-4 × (1 + abs(reference))`. With two planes the first two matrices
still had 45 and 17 failures. Three planes passed for these test inputs.

An engine prototype applied INT8 XMX only to the 256-input, 8,192-output
Q8_0 mixer projections. It transposed the original blocks on the GPU
and formed four residual planes with a power-of-two scale per batch.
Two warm 1,024-token requests took 8.424 and 8.454 s. The greedy IDs
matched, but the maximum absolute logit difference reached 0.670 on the
2,048-token check (RMS 0.0231). We discarded this variant.

#### Host indexer

For 8,192 pools of 128 channels and four index heads, the AVX-512F scoring
kernel took 49.87 µs per query and layer versus 194.59 µs for the
portable tiled loop. The first prototype contracted multiply and add
and changed a few scores. Explicit FP32 rounding of the product restored
agreement. The portable selector packs nonnegative scores and reversed
pool IDs into 64-bit ranks. On AVX-512F hosts the large-pool path instead
partitions scores in groups of 16, finds the threshold for the requested
rank, and takes the earliest ties while scanning in causal order.
At 8,192 pools and a budget of 512, selection took 7.15 µs versus
33.99 µs for the portable ranking code. The resulting indices matched
in 10,000 randomized trials. The checker also covers sorted, reversed,
all-equal, tied and partial-vector inputs.

#### Retuning the chunk size after IQ reuse

With eight-token chunks and up to four slots per expert group, a warm
16,384-token input took 151.860 s. At 32,721 tokens it took 311.013 s.
The corresponding decode speeds were 38.20 and 37.91 tok/s. All 48 IDs
at each length agreed with the control. This run issued 65,640 XMX
value-product kernels for 492,420 layer/token pairs including warm-up
and decode. The original executable issued 492,420 kernels.

Reusing expert weights changed the best chunk size. For 16 inputs and
eight routes per input, a single 64-bit word holds an eight-bit expert ID
and eight seven-bit slot indices. Slot zero is always first when present,
so subsequent zeros indicate unused slots. A subgroup evaluates one,
two, four or eight columns depending on the number of valid slots.
The following results include the 4- and 8-token tail kernels.

| Layout for 16 inputs | 1,024 tokens | 3,072 tokens |
| --- | ---: | ---: |
| Separate ID and slot arrays, four slots | 8.999 s | 28.170 s |
| Separate ID and slot arrays, eight slots | 10.327 s | 32.121 s |
| Packed word, four slots | 7.602 s | 23.806 s |
| Packed word, eight slots | 7.512 s | 23.549 s |

A second sweep reversed the order of the packed variants. Three warm
1,024-token requests took 7.519, 7.541 and 7.534 s with eight slots,
versus 7.590, 7.602 and 7.605 s with four. All output IDs agreed.
We also tried 32 inputs with four slots in separate arrays and 32
accumulators per dense row. Two 256-token requests took 6.757 and
6.747 s, versus 2.416 and 2.421 s with 16 inputs and the same layout.
We stopped the slower experiment before completing the longer cases.

The first use of new SYCL kernels can include device compilation.
In the initial sweep the first 41-token prompt took 3.355 s with the
packed eight-slot build. The warm-up of the repeat sweep took 0.558 s.
The throughput measurements below exclude process startup and warm-up.

#### Reproducing the measurements

For the long-window comparison we started each engine once, warmed it
with a 41-token prompt and then ran one 16,384-token request followed
by one 32,721-token request. Each used the same padding sentence as
`tools.sycl_decode_bench`. The engine reported zero reused tokens.
The last prompt plus 47 decode steps fills the 32,768 positions.
These tests measure throughput, memory growth and output agreement.
They do not measure long-range retrieval.

To repeat each input length with a full-length warm-up and a separate
timed request, run the following in the oneAPI shell. The regular
benchmark uses the median prompt time to report prefill throughput and
excludes the first generated token from the decode rate.

```sh
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu OPENBLAS_NUM_THREADS=1
for n in 16384 32721; do
  .venv/bin/python -m tools.sycl_decode_bench \
    --config docs/qwen4/sycl-b50-32k.json --pad-to "$n" --tokens 48 --runs 1
done
```

#### Long-window results on `f23bc7e3`

| Input | Previous prefill | New prefill | Change | Previous time | New time | Previous decode | New decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 91.43 tok/s | 122.44 tok/s | +33.9% | 179.191 s | 133.816 s | 37.32 tok/s | 38.31 tok/s |
| 32,721 | 87.13 tok/s | 119.03 tok/s | +36.6% | 375.533 s | 274.904 s | 35.96 tok/s | 38.19 tok/s |

All 48 greedy IDs at each length matched `275aa68d`. The two requests
and warm-up used 34,970 XMX value-product launches for 492,420 logical
operations, a 92.9% reduction in launches. Both runs reported 521
weight-cache misses and 1,907,236,864 staged bytes. We sampled process
residency on Intel PCI function `0000:07:00.0` every two seconds.
It peaked at 14.11 GiB for the control and 14.27 GiB for the new build.
The expert allocation stayed at 12,108,955,648 bytes. The sample interval
can miss short peaks.

The final build also matched the control byte for byte in the two full
logit comparisons. Its 2,048-input, 48-output run used 3,050 launches
for 20,800 logical XMX operations. The CPU suite passed 3/3 tests and
the B50 suite passed 4/4 including XMX. All four standalone FP16 and
INT8 matrix checks passed. The GPU tests cover the smaller tail kernels,
nonconsecutive routes with shared and separate inputs, and a 20-position
sparse budget with eight query heads per KV head.

For a less repetitive input we tokenized the first 2,048 tokens of
`docs/INTEL.md` at `275aa68d`, decoded that excerpt and appended
“Resume las limitaciones técnicas en español. Incluye las cifras
significativas y sus unidades.” The rendered prompt was 2,089 tokens.
Two requests after a short warm-up took 24.554 and 21.356 s on the
control, 18.560 and 18.447 s on the intermediate eight-token build,
and 20.035 and 16.305 s on the final build. All six responses agreed
on all 48 output IDs. The second full pass went from 97.82 to 128.12
input tok/s. Results depend on routing and input content.

#### XMX control on the same binary

The 1,024-token figures are medians of three timed requests. The
3,072-token case is a single warm request per setting. Both used the
32K window. All requests produced the same 48 IDs with and without XMX.

| Input | Prefill without XMX | Prefill with XMX | Decode without XMX | Decode with XMX |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | 131.79 tok/s | 135.92 tok/s | 35.66 tok/s | 40.63 tok/s |
| 3,072 | 121.73 tok/s | 130.45 tok/s | 29.56 tok/s | 39.06 tok/s |

The marginal gain from the matrix path is smaller than the total change
from the older build, which already used XMX. The preset retains XMX for
attention and the original packed GGUF weights for all projections.

#### Warm resident comparison and installation

A fresh run of the previous binary followed the candidate measurements.
Each case used the original 2,048-position preset, a full warm-up and
three timed requests. The figures below are medians. All archived IDs
matched, including the 512-token sequence and the three independent
128-token prompts. For 512 outputs the control measured 41.234, 41.275
and 41.219 tok/s, and the candidate 41.325, 41.718 and 41.644 tok/s.

| Input / output | Previous prompt | New prompt | Previous decode | New decode |
| --- | ---: | ---: | ---: | ---: |
| 41 / 48 | 506.35 ms | 384.83 ms | 41.650 tok/s | 41.587 tok/s |
| 256 / 48 | 2,632.74 ms | 1,937.60 ms | 41.178 tok/s | 41.458 tok/s |
| 62 / 512 | 681.79 ms | 506.96 ms | 41.234 tok/s | 41.644 tok/s |

The previous installation used the tested binaries from `pack8-build/`.
The engine SHA-256 is
`5d65ae0fc12c12e0da5ab34cbdd4013f710e29ca38ba8cb07b5cd357229fd642`.
The original engine and checker remain in `benchmarks/b50-32k-275aa68d/`.
The previous engine SHA-256 is
`d8b9c44b84ddb3748e857be1814955c5678061ca4a80b36c974a3692dc9752be`.

An independent post-install run reproduced 512/512 IDs at 41.247 tok/s.
The 25 samples with over 14,000,000 KiB resident showed a mean board
power of 70.00 W, peak package and memory temperatures of 67 °C and
66 °C, 32 GT/s ×8 links, PL2 in all samples and no thermal or PROCHOT
events. No power limits were changed. The 32K preset also reproduced
the 48 archived IDs on a 256-token prompt at 131.82 input tok/s after
a full warm-up. These rates are measured operating points. Neither
the power-limit indication nor the batch sweep establishes an absolute
throughput ceiling for the B50.

### B50 recurrent and MoE prefill

These measurements use the same two-part Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
model, 13,824 MiB cache, resident experts, greedy sampling, thinking off
and XMX attention as the preceding 32K runs. The control is the engine
installed at `2fc72ee0`. The binaries, scripts, logs, token IDs and
experimental builds are in `benchmarks/b50-moe-2fc72ee0/` on the Intel
server. The two presets are unchanged.

#### Recurrent updates

The old loop submitted the convolution, delta update and normalization
for each token. The new path submits four kernels per chunk. Convolution
reads the previous ring and the raw inputs in parallel. A separate copy
saves the last four samples after all reads finish. Chunk lengths are
multiples of four, so the ring cursor stays in place. Each subgroup of
32 lanes keeps one 128-element FP32 delta row in registers across the
chunk, updating it sequentially. The final normalization and gate run
across the whole chunk.

In a 16-token microbenchmark with 32 value heads and 16 key heads,
the median time fell from 192.29 to 49.68 µs. This excludes the input
and output projections. Interleaving tap selection with accumulation
changed rounding on the B50. We kept the four samples in registers
before applying the original dot product. The device test primes the
ring, processes 64, 32, 16, eight and four tokens and resumes decode.

#### Expert projection sweep

The router still chooses and scales experts separately for each input.
Each IQ kernel evaluates exactly one to eight active columns, including
odd counts. Power-of-two fanouts use shifts to recover token indices.
A group can reference any of 512 route slots. Its 16-bit indices and
the FP32 mixture weights live in device memory. The generic multi-token
path passes up to 128 IDs per submission. Passing all arguments by value
exceeded the B50's 2,048-byte kernel argument limit at 64 inputs.
The single-token path still passes its small arrays by value.

Dense projections cover independent tiles of at most 16 inputs. The
first sparse query projection now stages its matrix on a cache miss
before submission. Previously a cold query could force an entire
64-token chunk through the single-token attention path. The 66-token
XMX test with a 20-position sparse budget caught this regression.

Screening used a short warm-up, no prefix reuse and 48 greedy outputs.
At 1,024 inputs the 16-token implementation reached 143.33 tok/s with
batched recurrence alone. A shared table for expert groups reached
145.98 tok/s, using shifts reached 150.65 and specializing odd counts
reached 153.99. Transposing the activations fell to 129.16 tok/s.
We also rejected vector loads, a fused gate/up experiment and a different
dense tile order. These screening points are individual measurements or
two-request averages, not independent speedups to add together.

| Maximum prompt chunk | 1,024 inputs (tok/s) | 3,072 inputs (tok/s) |
| ---: | ---: | ---: |
| 16, original engine | 138.76 | 132.56 |
| 16, new recurrent and expert code | 154.09 | 146.88 |
| 32 | 167.80 | 159.68 |
| 64 | 177.18 | 167.78 |
| 128 | 177.22 | 167.51 |
| 256 | 172.90 | 160.94 |
| 512 | 171.57 | 153.87 |

The two 16-token rows use medians of three requests at 1,024 inputs.
The 256 and 512 rows average two requests at that length and cap the
attention scratch batch at 32. The remaining cells are single requests.
Repeating the 64 and 128 tests gave 175.82 and 177.35 tok/s at 1,024
inputs and 166.71 and 167.34 at 3,072. We chose 64 for its smaller
temporary buffers and shorter intervals between cancellation checks.

#### End-to-end results on `445ddd67`

All requests used a 32,768-position window with no prefix reuse. The
first two rows are medians of three timed requests. The other rows use
one warm request per length. The 16K and 32K controls come from the
archived `pack8Long` measurements above. The shorter controls were
rerun from the saved binary. The synthetic prompt includes the same
rainbow question and padding used by the benchmark.

| Input | Previous tok/s | New tok/s | Change | Previous time | New time | New decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 135.22 | 165.70 | +22.5% | 1.893 s | 1.545 s | 41.64 |
| 1,024 | 138.76 | 176.89 | +27.5% | 7.380 s | 5.789 s | 40.95 |
| 3,072 | 132.56 | 168.51 | +27.1% | 23.174 s | 18.231 s | 39.39 |
| 16,384 | 122.44 | 154.79 | +26.4% | 133.816 s | 105.845 s | 37.94 |
| 32,721 | 119.03 | 150.38 | +26.3% | 274.904 s | 217.591 s | 38.21 |

Each request matched all 48 output IDs. At 32,721 inputs the 47
subsequent decode steps fill the window. Across the two long requests
and their shared warm-up, the number of XMX launches fell from 34,970 to
11,830 for the same 492,420 logical operations. The B50 process peaked
at 14.32 GiB resident in two-second samples, up from 14.27 GiB.
Cache misses stayed at 521 with 1,907,236,864 bytes staged.

We sampled the Intel card once per second during the long requests.
The monitor started partway through the 16K request. Dropping the first
and last two samples of each interval left 92 and 215 samples. Both
intervals averaged 70.00 W with a median frequency of 2,050 MHz. All
307 samples indicated PL2. None indicated thermal throttling or PROCHOT.
Peak package and VRAM temperatures were 69 and 66 °C. These measurements
describe the tested workload at factory power. The chunk sweep cannot
establish an absolute hardware ceiling.

Byte comparisons of the complete FP32 logits passed for 20 inputs and
32 outputs and for 2,048 inputs and 48 outputs, covering 19,865,600
finite scores. The latter used 2,110 XMX launches for 20,800 logical
operations. The CPU suite passed 3/3 tests, the B50 passed 4/4 including
XMX, and both shapes of the standalone FP16 and INT8 checks passed.
The IQ routing tests compare all 512 slots against generic projections.

#### Time per input token

We instrumented the host around the layer stages in separate profiling
builds. These are elapsed times including queue waits, copies and host
work. They average three consecutive 256-token intervals ending at
positions 2,305, 2,561 and 2,817 of a 3,072-token request. Each entry
sums the corresponding work across all layers.

| Stage | Control (ms) | Optimized, 16 inputs (ms) | Optimized, 64 inputs (ms) |
| --- | ---: | ---: | ---: |
| Embedding and remaining work | 0.260 | 0.259 | 0.259 |
| Mixers | 1.231 | 1.243 | 1.071 |
| Recurrent blocks | 1.864 | 1.522 | 1.506 |
| Attention | 1.570 | 1.601 | 1.535 |
| MoE | 3.192 | 2.670 | 2.062 |

The recurrent stage spent 19.2% less time per token and MoE spent
35.4% less. MoE remains the largest measured stage. Launching a
separate kernel per group size reached 173.27 tok/s at 1,024 inputs
and 165.79 at 3,072. At 1,024 inputs a cap of four routes per group
averaged 169.63 tok/s and a cap of 16 averaged 162.99. We retained one
grouped submission per projection with at most eight routes per group.

A second paired test after the long runs gave 136.11 and 175.60 input
tok/s at 1,024 tokens (three-run medians), then 130.50 and 167.83 at
3,072 tokens (single requests). Decode measured 40.72 and 40.60 tok/s
at 1,024 and 39.09 on both builds at 3,072. All 48 IDs matched again.

#### Text and sustained decode

Using the same 2,089-token technical excerpt described above, the saved
engine took 20.803 and 16.543 s. The new build took 13.889 and 12.578 s.
The second passes reached 126.28 and 166.08 tok/s. All four replies had
identical 48-token sequences.

With the original 2,048-position preset, the following medians use a
full warm-up followed by three timed requests. The two binaries matched
the archived IDs for each input and all three additional 128-output
prompts. The 512-output decode rates were 41.225, 41.188 and 41.276
tok/s on the saved engine and 41.204, 41.163 and 41.177 on the new one.

| Input / output | Previous prefill | New prefill | Previous decode | New decode |
| --- | ---: | ---: | ---: | ---: |
| 41 / 48 | 381.96 ms | 346.76 ms | 41.678 tok/s | 41.287 tok/s |
| 256 / 48 | 1,915.89 ms | 1,569.43 ms | 41.808 tok/s | 41.311 tok/s |
| 62 / 512 | 507.46 ms | 451.13 ms | 41.225 tok/s | 41.177 tok/s |

For a second long-context check, we padded the 62-token list request
to 16,384 inputs in the 32K preset. Each binary first processed the
unpadded prompt with 48 outputs. Both then produced the same 512 IDs
on the padded input with no prefix reuse. The control took 134.666 s
for prefill (121.66 tok/s) and decoded at 35.81 tok/s. The candidate
took 105.839 s (154.80 tok/s) and decoded at 38.57 tok/s. This is one
paired run. The shorter repeated tests do not show a consistent decode
speedup.

#### Installation

The Intel workspace uses the engine and checker from `stage64-build/`.
The engine SHA-256 is
`2b551796f21fd9746b0fb5be0f88483aba66a67902613dcad47249227a3bde5e`.
The previous executables and original sources remain under
`benchmarks/b50-moe-2fc72ee0/`. The installed engine reproduced all
512 archived IDs on the 2K preset at 39.81 tok/s in a separate run.
The 26 high-residency samples averaged 69.99 W with no thermal or
PROCHOT events. The 32K preset reproduced all 48 IDs after a full
256-token warm-up at 163.34 input tok/s and 41.43 decode tok/s.

### B50 prefill with four-row expert projections

We kept the two original Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS shards, 13,824 MiB
cache, resident experts, greedy decoding, thinking disabled and XMX
attention. The control is the engine at `08ff9130`. The control binaries,
profiling builds, XMX prototype and request logs are in
`benchmarks/b50-moe-08ff9130/` on the Intel server. The B50 ran at the
factory power limit with oneAPI 2026.2.1 and Level Zero.

#### Routed experts

We profiled the SYCL events for the 15 full 64-token chunks of a
1,024-token prompt. Across 600 layer calls, 26,325 groups contained
eight routes each, covering 68.6% of the 307,200 route slots. IQ3_S
accounted for 57.3% of routed projection time. The profiling build
waits after each projection, so we measured throughput separately.
The same route histogram appeared in both runs. Summing the gate,
up and down kernel times across the 40 layers gave 1.534 ms per
input token on the control and 1.129 ms on the new build, a 26.4%
reduction. This excludes routing, the shared expert, uploads and
the final weighted sum.

Reusing an activation across four rows gives each lane up to 32 live
FP32 accumulators plus the decoded weights. With default register
allocation, an early four-row prototype fell to 75.81 input tok/s.
Requesting 256 general-purpose registers per hardware thread through
the Intel SYCL GRF property gave 211.28 tok/s with four rows and
202.63 with two in single warm screening runs including the new dense
and PLE projections. Automatic allocation gave 211.04 with four rows.

The four-row kernel runs on Battlemage G21 when the compiler provides
the GRF extension and the row count is divisible by four. Other even
heights use two rows. Odd heights use individual route slots. The
single-vector path still uses one row. The router order, per-lane
channel order and subgroup reduction are unchanged. The projection
checker covers all six routed IQ formats, including 512 slots, and
tests six-row and three-row IQ3_S experts.

For shared experts and other dense projections we reuse activations
across four Q8_0, BF16 or F32 rows where the output height allows it.
Wide projections with few rows keep their 256-lane reduction. PLE
constructs the n-gram hashes in order with a temporary token history,
then projects keys and values in two batches. Only the original causal
loop updates convolution history. If a matrix does not fit, the token
path resumes with the previous history intact. The mixer reuses two
host buffers across the layers of each chunk.

#### XMX INT8 experiment

The isolated test used 64 IQ3_S experts with eight synthetic vectors
each. Each timing is the median of nine groups of 40 submissions after
three warm-ups. The XMX kernels used 8×16×32 signed integer tiles,
applied each 32-channel scale in FP32 and decoded the grids in the
kernel. Timings exclude the rearrangement of packed codes and splitting
the inputs into signed residual planes. The control uses the original
one-row kernel on the same weights and inputs.

| IQ3_S projection | Packed FP32 | XMX 1 plane | XMX 2 planes | XMX 3 planes |
| --- | ---: | ---: | ---: | ---: |
| Layer 7 gate, 2,048 → 512 | 1,041.47 µs | 176.61 µs | 263.42 µs | 296.09 µs |
| Layer 0 down, 512 → 2,048 | 982.16 µs | 231.21 µs | 263.62 µs | 292.40 µs |

One plane failed the projection tolerance. Three planes reduced maximum
absolute differences to 2.51e-6 or less on these inputs. In a separate
end-to-end trial, we kept the original GGUF layout in VRAM, gathered
the actual route groups and formed four residual planes on device.
This reached 183.16 tok/s at 1,024 inputs versus 195.05 and 195.03 for
the corresponding two-row FP32 implementation. The 48 greedy IDs
matched at 2,048 inputs, but the maximum logit difference was 0.670
and RMS was 0.0232. We discarded this variant. XMX remains in attention.

#### End-to-end results on `899da8fd`

The 32K preset ran a 41-token warm-up followed by timed requests with
48 greedy outputs and zero prefix reuse. The synthetic prompts use the
same Spanish padding as `tools.sycl_decode_bench`. The control ran three
times at 1,024 and once at 3,072. The 256 and long-context controls are
the archived `stage64` runs above with the same executable hash. The
new build ran three times at 256, five at 1,024, twice at 3,072 and
once at each longer length. The table gives medians for repeated runs.

| Input tokens | Control tok/s | New tok/s | New prefill time | New decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 165.70 | 194.11 | 1.319 s | 41.62 |
| 1,024 | 179.71 | 213.13 | 4.805 s | 41.27 |
| 3,072 | 170.79 | 202.37 | 15.180 s | 39.36 |
| 16,384 | 154.79 | 183.71 | 89.182 s | 38.34 |
| 32,721 | 150.38 | 177.60 | 184.245 s | 38.28 |

All 48 IDs matched at each length. At 1,024 inputs the five rates
ranged from 212.97 to 213.35 tok/s. The two 3,072-token requests reached
202.79 and 201.95. At 32,721 inputs the 47 additional decode steps fill
the 32,768-position window. On these two long requests and the warm-up
the engine recorded 521 cache misses, 1,907,236,864 bytes staged and
11,830 XMX attention launches. Sampling every two seconds gave a peak
process residency of 14.25 GiB.

The 2,089-token technical excerpt used above reached 128.64 then
166.69 tok/s on the saved executable and 197.69 then 198.31 on the
new one. All four responses matched. The 200 tok/s result depends on
prompt content and length.

After dropping the first and last two seconds of each long request,
the 86 and 182 remaining one-second samples averaged 70.00 W on each
request. All reported PL2. None reported thermal throttling or PROCHOT.
Peak package and VRAM temperatures were 69 and 66 °C. These measurements
do not establish an absolute throughput limit.

#### Precision and sustained decode

The CPU suite passed 3/3 tests and the B50 passed 4/4 including XMX.
The standalone FP16 and INT8 checks passed both tile shapes. The
20-input / 32-output and 2,048-input / 48-output dumps matched the
reference byte for byte across 19,865,600 finite FP32 logits.

On the 2,048-position preset, the 62-token list request generated the
same 512 IDs in a warm-up and three timed runs. Decode reached 41.428,
41.342 and 41.322 tok/s. The previous median was 41.177 tok/s.

With the list request padded to 16,384 tokens, each run started with
an unpadded 48-output warm-up. The new engine, the saved control and
a repeat after installation all reproduced the 512 archived IDs.

| 16,384 inputs / 512 outputs | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| New build | 183.98 | 37.18 |
| Saved control | 155.00 | 38.50 |
| Same new build after installation | 183.71 | 38.68 |

Both new runs shortened prefill by more than 16 seconds. The first
decode slowdown did not repeat. These runs show no consistent change
in sustained decode.

#### Installed engine and XMX control

The installed engine has SHA-256
`7104d686d504c5b540ae511efd71f22e6f1837477f91adada8bb6dc11121e4f5`.
We retained the previous engine and checker in the benchmark directory.
After a full 1,024-token warm-up, two timed runs per setting of the
same installed executable gave the following medians. All 48 output
IDs matched with and without XMX attention.

| Attention | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| XMX disabled | 200.77 | 35.27 |
| XMX enabled | 209.82 | 40.71 |

To reproduce this comparison, run each command in the Intel environment
with the same two GGUF shards and no competing GPU workload.

```sh
python3 -m tools.sycl_decode_bench --config docs/qwen4/sycl-b50-32k.json --pad-to 1024 --runs 2
python3 -m tools.sycl_decode_bench --config docs/qwen4/sycl-b50-32k.json --pad-to 1024 --runs 2 --no-xmx
```

### Long-context prefill on the B50

The control is the saved `70e745aa` engine (SHA-256 starting with
`7104d686d504`). The hardware, IQ3_XXS shards, 13,824 MiB weight
cache, resident experts and XMX settings match the preceding tests.

#### Profiling and implementation

A separate instrumented control run reached 185.19 tok/s at 16,384
inputs. The time spent on host selection across ten attention layers
grew from 81 µs per input token around position 3,073 to 199 µs around
8,193 and 366 µs around 15,361. The device attention block, including
projections and transfers, rose from 605 µs just before sparse selection
to 1,166 µs just after it. In a separate event trace, copying selected
values alone took about 399 µs per token, compared with 267 µs for
query-key scores and 120 µs for the XMX value product.

Reading selected values directly into matrix B removed a 128 MiB
temporary for a 64-token batch. At position 3,073 the attention block
fell to 742 µs, then to 666 µs with eight heads sharing each key.
The direct load was slower for single-token decode, which retains the
compact buffer. With oneTBB, host selection at this point fell to
about 28 µs. The combined build also overlaps selection with GPU
projections and normalizes independent mixer inputs concurrently.
It preserves each dot product's reduction order and the two FP16
probability terms accumulated in FP32.

#### First comparison with 64-token chunks

At `9b0ec88e`, the 32K preset ran one 41-input warm-up, then two requests at each
length in the same process. Each generated 48 greedy tokens with
thinking off and zero prefix reuse. The input uses the same repeated
Spanish sentence and question as `tools.sycl_decode_bench`. The control
column uses the archived single run per length from the preceding
section. Medians use the two new timings.

| Inputs | Control tok/s | Run 1 tok/s | Run 2 tok/s | Median tok/s | Median prefill | Median decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 183.71 | 209.54 | 208.43 | 208.98 | 78.400 s | 38.35 |
| 32,721 | 177.60 | 207.13 | 207.09 | 207.11 | 157.989 s | 38.31 |

All four requests matched all 48 control IDs. The last prompt and 47
subsequent positions fill the 32,768-position window. Median prefill
throughput increased by 13.8% and 16.6%. Over the warm-up and four
requests the engine recorded 23,120 XMX attention launches, 521 cache
misses and 1,907,236,864 bytes staged. Sampling the process every two
seconds gave a peak of 14.13 GiB resident in VRAM.

Excluding the first and last two seconds of each request, the four
runs averaged 70.00 W each. All 461 one-second samples reported PL2.
None reported thermal throttling or PROCHOT. Package and VRAM
temperatures peaked at 69 and 66 °C. Power limits were unchanged.

For independent measurements with a full-length warm-up per command,
use the same preset and GGUF shards in a oneAPI shell.

```sh
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu OPENBLAS_NUM_THREADS=1
python3 -m tools.sycl_decode_bench --config docs/qwen4/sycl-b50-32k.json --pad-to 16384 --tokens 48 --runs 2
python3 -m tools.sycl_decode_bench --config docs/qwen4/sycl-b50-32k.json --pad-to 32721 --tokens 48 --runs 2
```

#### Precision and cache state with 64-token chunks

The SYCL CPU tests passed 3/3. The B50 passed 4/4 with and without
oneTBB, including the 386-token test with eight heads per KV head, a
dense-to-sparse transition and a subsequent fully sparse chunk. The four
standalone FP16 and INT8 XMX checks passed.

Fresh processes dumped 32, 48 and 48 steps of 248,320 logits for
prompts of 20, 2,048 and 4,096 tokens. All 31,784,960 finite FP32
values matched the saved control byte for byte. The 4,096-token dump
also matched with oneTBB disabled.

Cache state matters on the 4,096-token prompt. With both the saved
control and the new build, the first server response matched the CLI
dump. On the second request the first change was at output token 30.
Comparing like for like, the two builds agreed on all 48 IDs for both
the first and second requests. With a warm weight cache, prefill rose
from 197.41 to 211.48 tok/s on this pair. No prompt prefix was reused.

The short list prompt reproduced the 512 reference IDs in three warm
runs, with median decode of 41.25 tok/s. Padding it to 16,384 inputs
gave 208.59 tok/s prefill and 35.26 tok/s decode, again matching all
512 IDs. This run followed substantial host paging during the document
tests below.

#### File-backed embeddings and larger MoE batches

The synthetic prompt repeats a small set of n-grams. To exercise a
larger set, we tokenized the following files from `70e745aa`, joined
by two newlines in this order.

1. `docs/INTEL.md`
2. `docs/API.md`
3. `docs/BENCHMARK.md`
4. `docs/qwen4/README.md`

We decoded the first 16,343 or 32,680 document tokens, appended a
newline and the question “Resume las limitaciones técnicas en español.
Incluye las cifras significativas y sus unidades.” and rendered the user
message with thinking disabled. This gave 16,384 and 32,721 inputs
respectively. The first request in each process used just the question
and its leading newline (40 tokens).

On the first document pair, the 64-token build reached 120.38 and
182.20 tok/s. The saved control subsequently reached 143.13 and
161.56 tok/s. All IDs matched. These are measurements with different
file cache states. On the first 16K request the process read over 10 GB
from storage and the host experienced memory pressure. The n-gram
shard alone occupies about 20.27 GiB on a machine with 32 GiB of RAM.

On Linux we applied `MADV_RANDOM` to the embedding table mapping to
avoid reading neighboring pages on each scattered lookup. Independent
lookups run concurrently when oneTBB is available. The convolution
still advances the history in token order, including at EOS boundaries.
With 64-token chunks, the next pair of requests read 621 and 496 MiB
from storage and reached 187.39 and 191.25 tok/s. Repeating the pair
with zero physical reads gave 195.29 and 194.94 tok/s. File cache
warmth and reuse of a model's KV prefix are independent. Every request
in these comparisons processed every prompt token again.

With the direct XMX value loads, the B50 had room for larger chunks.
More tokens per chunk let the engine reuse a routed expert's weights
across more inputs. Groups still contain at most eight slots. A full
chunk can now contain 2,048 routes. On the first 4,055 document tokens
plus the same question and template, two warm requests per setting gave
the following prefill rates.

| Chunk size | Run 1 tok/s | Run 2 tok/s |
| ---: | ---: | ---: |
| 64 | 198.94 | 199.00 |
| 128 | 206.66 | 206.68 |
| 256 | 207.84 | 207.86 |

The second requests all generated the same 48 IDs. Parallelizing the
router with 128-token chunks gave 207.04 and 207.46 tok/s. We kept
the serial router and the 256-token chunk. This increases the interval
between cancellation checks to about 1.25 seconds at 205 tok/s.

#### Results with 256-token chunks

We ran each workload in a separate warm process with oneTBB enabled.
The sentence benchmark used the 41-token warm-up and length order
described above. The technical benchmark used a 40-token warm-up, then
alternated the two lengths twice. All four technical requests recorded
zero physical reads in the engine's Linux `/proc/PID/io` counters.
Medians divide input length by median prompt time.

| Input | Tokens | Run 1 tok/s | Run 2 tok/s | Median tok/s | Median prefill | Median decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeated sentence | 16,384 | 210.76 | 210.92 | 210.84 | 77.708 s | 38.35 |
| Repeated sentence | 32,721 | 209.92 | 210.06 | 209.99 | 155.820 s | 38.21 |
| Technical document | 16,384 | 205.86 | 205.05 | 205.45 | 79.745 s | 38.55 |
| Technical document | 32,721 | 204.58 | 204.46 | 204.52 | 159.990 s | 38.18 |

All eight requests processed the complete prompt without prefix reuse.
The 384 output IDs agreed with the corresponding saved control outputs.
On the repeated sentence the two median rates improved by 14.8% and
18.2% over `70e745aa`. Warm technical throughput improved by 5.2%
and 4.9% over the 64-token version with the same PLE changes. These
tests do not establish cold-storage performance, long-range retrieval
quality or an absolute hardware limit.

On the repeated sentence, the warm-up and four requests used 11,680
XMX attention launches, 521 cache misses and 1,907,236,864 bytes staged.
Peak sampled VRAM residency was 14.24 GiB. All 456 interior one-second
samples reported PL2, with no thermal or PROCHOT events. The four
requests averaged 70.00 W each. Package and VRAM temperatures peaked
at 69 and 66 °C.

#### Validation of `919efae9`

The 256-token build passed 3/3 SYCL CPU tests and 4/4 GPU tests.
The 450-token XMX test covers an EOS inside the first full chunk,
another at its end, a mixed dense/sparse chunk and a fully sparse
chunk. Its maximum absolute logit error against the miniature scalar
model was 0.000063. The standalone FP16 and INT8 checks passed both
tile sizes. All three full-model dumps again matched the saved
`70e745aa` control byte for byte across 31,784,960 FP32 logits.

The 16,384-input list prompt reached 212.24 tok/s prefill and 38.71
tok/s decode over 512 outputs. The corresponding saved control reached
183.71 and 38.68. On the 2,048-position preset, the 62-token list
prompt reached 41.328, 41.309 and 41.302 decode tok/s in three warm
512-output runs. Every list generation matched the 512 reference IDs.
The standard 41- and 256-token prompts also matched all 48 IDs each.

The separate build without oneTBB passed 4/4 GPU tests and matched
the 4,096-input FP32 dump exactly. The regular build reproduced both
the first and second 4,096-input server responses of the saved control
at 214.32 and 215.61 tok/s respectively. The cache-state difference
described above remains observable.

The validated engine SHA-256 is
`e13b30a68615d305fa0aa19b6901f3bed74d676096764e8e472ec593059471f1`.
The previous engine, checker and raw measurements are in
`benchmarks/b50-long-70e745aa/` in the Intel benchmark workspace.

### Cold document prefill and vectorized MoE on the B50

The control was a fresh build of `8d5a71fc` and the candidate was
`60f42017`. Both ran on the same 16 GiB Arc Pro B50 with oneAPI
2026.2.1, oneTBB, Level Zero, the 32K preset, 13,824 MiB of cache,
resident experts, XMX attention, greedy sampling and thinking off.
The GGUF shards and the stock 70 W setting were unchanged.

#### Profiling routed experts

We enabled SYCL queue event profiling in separate builds and summed
device kernel times for the three full 256-token chunks of the
1,024-token sentence benchmark. Each figure is the mean of two runs,
in microseconds per input token across the model. The extra event
waits make the profiling builds unsuitable for end-to-end timing.

| Grouped projection variant | Routed IQ | IQ3_S subset | Down subset |
| --- | ---: | ---: | ---: |
| Control | 1,063.21 | 630.02 | 473.06 |
| Vector loads only | 985.62 | 580.37 | 437.43 |
| Vector stores only | 989.19 | 588.43 | 424.17 |
| Both in the final kernel | 914.26 | 536.80 | 393.82 |

IQ3_S and down overlap. The combined change saved 149 µs per token
(14.0% of routed projection time). The inner loop visits the same
eight channels in the same order. Lane zero stores consecutive rows
of the same route together. The single-row kernel retains scalar
loads. Expert selection, mixture weights and quantization are unchanged.

Sorting groups by expert, transposing activations, grouping four
subgroups per work-group and unrolling the block loop did not produce
a repeatable gain. A specialized host top-eight insertion loop gave
217.55 and 217.30 tok/s against 217.36 and 217.58 for the original
router. We retained the original. With the first lookahead prototype,
512-token chunks reached 198.12 cold and 201.57 warm on a 4,096-input
technical document, below 203.25 and 208.37 for 256-token chunks.

#### Isolating file reads

We used the technical prompts described above, with the same files at
`70e745aa`, tokenizer, question and 48 greedy outputs. The first shard
was unchanged. The second was a private, byte-for-byte copy on the same
NVMe filesystem. Before opening a fresh engine for each pair, the
benchmark requested `POSIX_FADV_DONTNEED` on that private copy
only. We never cleared the system page cache. Each engine first
processed the 40-token question alone to warm the weights and kernels.
The first full document request is called cold here. The next request
repeated the whole input with no KV reuse. Timings exclude loading
the model and preparing the private file.

Linux `/proc/PID/io` read-byte deltas cover the whole request including
decode. They include other file reads by the engine. We used these
counters to check the cache state because the advice is best effort.
At 16,384 inputs the initial control took 83.404 s and read 610.09 MiB.
A repeat took 82.534 s and read 566.68 MiB. With the same 566.68 MiB
read, sharing the prompt task arena for lookahead took 81.235 s.
Using one background reader took 79.723 s. This leaves the arena
available to normalize mixer inputs and rank sparse keys.

The final implementation also prepares shorter tail chunks. One
full 256-token lookahead holds 2 MiB of FP32 embeddings at width
2,048. The convolution and token history still advance only in the
ordered model loop. Reset discards unused embeddings.

#### Reproducing the document workload

Run the following from the repository root with the B50 environment
active. This extracts the original corpus without changing the checkout.
Use `32680` in place of `16343` for 32,721 inputs. The 47 decode steps
after the first output fill the remaining positions of the 32K preset.

```bash
corpus=$(mktemp -d)
git archive 70e745aa docs/INTEL.md docs/API.md docs/BENCHMARK.md docs/qwen4/README.md | tar -C "$corpus" -xf -
.venv/bin/python -m tools.sycl_decode_bench \
    --config docs/qwen4/sycl-b50-32k.json \
    --document "$corpus/docs/INTEL.md" --document "$corpus/docs/API.md" \
    --document "$corpus/docs/BENCHMARK.md" --document "$corpus/docs/qwen4/README.md" \
    --document-tokens 16343 --tokens 48 --runs 1 \
    --prompt 'Resume las limitaciones técnicas en español. Incluye las cifras significativas y sus unidades.'
```

The benchmark prints the SHA-256 of the JSON input IDs, warms the
engine with the question alone and reports the first full request
separately. The median covers only the subsequent full requests. Each
must reproduce the first document response with zero reused inputs.
On Linux, `read_bytes` includes storage reads during generation.
The tool leaves the page cache alone, so the first request can already
be warm. To reproduce the isolated cold test, point a temporary preset
at a private model directory with a link to shard one and an independent
copy of shard two. After syncing the copy and closing any previous
engine, apply the file advice described above only to that copy before
each process launch.

| Inputs | SHA-256 of input IDs |
| ---: | --- |
| 16,384 | `9ba0ecbb1191b6d164e0ec61fb9674641382d56b870d0f68bcf6c76fb2da3063` |
| 32,721 | `0bec0b9231856e90cce1f0a0124f795ef10e3b7925af3c3591ce3ea74457f07c` |

#### Long document measurements

The candidate ran two independent pairs per length. Each pair used a
fresh process, a question-only warm-up, a first full request after file
advice and a second full request. The rates below use input tokens
divided by median prefill time. The read columns give both measurements
in MiB. Decode rates exclude the first output token.

| Input | Pass | Prefill A tok/s | Prefill B tok/s | Median tok/s | Median time | Reads A / B | Decode tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | Cold | 211.32 | 211.49 | 211.41 | 77.500 s | 566.68 / 566.68 | 36.92 |
| 16,384 | Repeat | 211.34 | 211.60 | 211.47 | 77.477 s | 0 / 0 | 38.97 |
| 32,721 | Cold | 210.77 | 210.69 | 210.73 | 155.273 s | 1,051.84 / 1,051.84 | 37.48 |
| 32,721 | Repeat | 209.35 | 210.74 | 210.04 | 155.785 s | 20.56 / 0 | 39.12 |

All 384 output IDs agreed with the saved technical references. The
first 32K repeat still incurred physical reads. Additional experimental
builds ran on the host during that request. In the other 32K pair the
repeat read zero bytes and prefill times differed by 31 ms. Lookahead
can hide most of the storage latency for known prompt tokens. It
cannot prepare the next generated token before sampling it.

Each process logged 521 weight cache misses and 1,907,236,864 bytes
staged, with the same number of bytes still cached at exit. Peak
sampled residency was 14.27 GiB. After dropping the first and last
two samples of each request, all 899 one-second samples showed PL2.
Each request averaged 70.00 W. Median frequency was 2,000 MHz and
peak package and VRAM temperatures were 69 and 66 °C. There were
no thermal or PROCHOT events. This describes the observed range at
stock power for this model and corpus. It does not establish a
hardware upper bound or measure model startup or retrieval quality.

The control also ran twice from cold per length. Its single second
pass per length read zero bytes.

| Inputs | Cold A tok/s | Cold B tok/s | Cold median tok/s | Repeat tok/s | Cold reads A / B MiB | Candidate cold speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 196.44 | 198.51 | 197.47 | 204.25 | 610.09 / 566.68 | +7.06% |
| 32,721 | 197.54 | 199.45 | 198.49 | 205.04 | 1,095.75 / 1,051.84 | +6.17% |

Comparing only the second cold control with the candidate median at
the same read volume, prefill fell from 82.534 to 77.500 seconds at
16K and from 164.056 to 155.273 seconds at 32K.

For an independent check with few distinct n-grams, the 1,024-input
repeated sentence ran three times after a 41-token warm-up. These
builds used normal queues without per-kernel profiling. All 48 output
IDs matched on every run.

| Build | Run 1 tok/s | Run 2 tok/s | Run 3 tok/s | Median tok/s |
| --- | ---: | ---: | ---: | ---: |
| Control | 216.12 | 216.35 | 216.26 | 216.26 |
| PLE lookahead | 216.80 | 216.59 | 216.52 | 216.59 |
| PLE lookahead and vectorized MoE | 223.65 | 223.66 | 223.70 | 223.66 |

#### Validation of `60f42017`

The SYCL CPU suite passed 3/3 tests and the B50 passed 4/4 including
XMX. The 770-token miniature model now exercises three full 256-token
chunks with EOS boundaries. Maximum absolute logit error against the
scalar model was 0.000273. Both shapes of the standalone FP16 and
INT8 XMX checks passed. The full model matched all 31,784,960 finite
FP32 logits byte for byte on the 20/32, 2,048/48 and 4,096/48
input/output tests. As in the previous release, the 4,096-token
synthetic prompt can give different outputs on the first and second
server requests. We compared corresponding cache states.

On the 2,048-position preset, the standard 41- and 256-token prompts
reproduced the 48 reference IDs each. Decode medians were 41.59 and
41.45 tok/s. The 62-token list request matched the 512 reference IDs
and reached 41.36 tok/s across three warm runs.

With the list request padded to 16,384 tokens and the 32K preset,
each fresh engine first generated 48 tokens on the unpadded question.
All three long generations matched the 512 saved IDs.

| 16,384 inputs / 512 outputs | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Candidate first run | 219.52 | 37.17 |
| Fresh control | 211.32 | 39.00 |
| Candidate repeat | 217.86 | 39.18 |

Both prefill measurements beat the control. These observations show
no consistent decode gain.

### Four-row dense prefill on the B50

After the routed MoE changes, profiling still showed substantial
device time in the large dense matrices. Build `f59dcf87` adds a
Battlemage G21 path for Q4_K, Q5_K and IQ4_XS to `60f42017`. For
each 256-channel block a lane decodes eight weights per output row.
The four rows share one input load per channel and prompt token.
The kernel requests 256 registers per hardware thread, accumulates
32 FP32 sums per lane and stores four neighboring results together.
This preserves the channel sequence and subgroup reduction. It
requires no additional persistent copies of model weights. XMX
continues to accelerate attention.

With a 41-token warm-up and the 1,024-token repeated sentence, changing
the shape of the dense tile gave the following results. Each build
matched all 48 output IDs in both trials.

| Output rows × prompt tokens | Run 1 tok/s | Run 2 tok/s |
| --- | ---: | ---: |
| 2 × 16 | 257.28 | 258.09 |
| 4 × 16 | 80.76 | 80.45 |
| 8 × 4 | 203.05 | 203.28 |
| 4 × 8 | 259.52 | 259.67 |

An earlier set of three runs of the selected 4 × 8 kernel gave 251.76,
253.09 and 257.09 tok/s, compared with 223.66 median before tiling.
The small difference between 2 × 16 and 4 × 8 is within the observed
variation. Vectorizing only the stores of the shared expert and other
four-row Q8_0, BF16 and F32 projections gave 224.31 and 223.98 against
224.99 and 223.49 on the same baseline. We did not retain that change.

#### Precision and generation

The final projection checker exercises both 37-row fallback and 36-row
tiled Q4_K matrices, plus 36-row Q5_K and IQ4_XS matrices. It checks
prompt sizes from four through 256 against independent projections.
The CPU suite passed 3/3 tests and the GPU suite passed 4/4. The
standalone XMX FP16 and INT8 checks passed both shapes. The 770-token
XMX test had maximum absolute error 0.000273. All three full-model
logit dumps matched the saved reference byte for byte across 31,784,960
finite FP32 values.

The 41- and 256-token prompts matched all 48 output IDs each, with
median decode rates of 41.49 and 41.60 tok/s. The latter reached
228.68 tok/s prefill. The 62-token list request gave 41.46, 41.50 and
41.45 decode tok/s in three warm 512-output trials. With 16,384 inputs
and 512 outputs on the 32K preset the list request reached 253.20
tok/s prefill and 39.25 tok/s decode, compared with 211.32 and 39.00
on `8d5a71fc`. All 512 IDs agreed in every comparison.

The 4,096-input synthetic server test reproduced the control's first
and second responses exactly. Both builds changed at output token 30
between requests. The final build ran at 254.18 and 257.35 tok/s.
Separately, the document benchmark in `072d1d20` reproduced the
4,096-input technical workload and all 48 expected IDs on `60f42017`.
It reported 209,510,400 and zero bytes read on consecutive requests.

#### Cold technical documents with the final kernel

We repeated the [isolated file test](#isolating-file-reads) and
[document workload](#reproducing-the-document-workload) with the same
two inputs and fresh processes. Both copies of the 20.27 GiB n-gram
shard had SHA-256
`537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`.
Each column below divides the input length by the median of two
first-pass prefill times. Speedup is relative to the original control.

| Input | `8d5a71fc` tok/s | `60f42017` tok/s | `f59dcf87` tok/s | Final time | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 197.47 | 211.41 | 243.92 | 67.170 s | +23.52% |
| 32,721 | 198.49 | 210.73 | 242.43 | 134.973 s | +22.13% |

The cold 16K requests took 67.151 and 67.188 seconds. Each read
566.68 MiB. The cold 32K requests took 134.901 and 135.045 seconds.
Each read 1,051.84 MiB. Against the control runs with equal read
volumes this saved 15.36 and 29.08 seconds respectively.

All four repeat requests read zero bytes. Median repeat prefill was
243.82 tok/s at 16K and 242.32 at 32K. Median decode was 36.95 and
37.52 tok/s on the first requests, then 38.89 and 39.22 on repeats.
All eight requests processed the entire prompt and reproduced all
384 reference output IDs.

Each pair again recorded 521 misses and 1,907,236,864 bytes staged
and retained. Peak sampled residency was 14.27 GiB. All 775 interior
one-second samples indicated PL2. Mean power was 70.00 W for each
request. Median clock was 1,983 MHz and peak package and VRAM
temperatures were 69 and 66 °C, with no thermal or PROCHOT events.
This gives a measured range of 242–244 input tok/s for these technical
documents at stock power. Other kernels, inputs and model layouts may
give different results.

#### Projection time by format

The same [event profiling procedure](#profiling-routed-experts)
gave these mean device times in microseconds per input token.
Totals cover the profiled projection kernels only.

| Build | Routed IQ | Q4_K and Q5_K | IQ4_XS | Q8_0 | Other | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8d5a71fc` | 1,063.21 | 1,168.81 | 472.28 | 679.39 | 242.09 | 3,625.79 |
| `60f42017` | 914.26 | 1,147.64 | 469.59 | 676.47 | 238.94 | 3,446.91 |
| `f59dcf87` | 922.23 | 638.79 | 368.20 | 682.87 | 241.27 | 2,853.36 |

Total projection time fell 21.3% relative to the original build.
Routed IQ remains the largest measured group. Reducing the time
spent reading the n-gram shard further would have little impact on
these runs because prefill already overlaps the reads with compute.

The validated engine SHA-256 is
`59c1165200c6ea1f181bdc5c8149b72a0ff1c4f590f01f3acac1d2c9b5db5490`.
The previous engine and checker, benchmark scripts, per-request IDs
and telemetry are in `benchmarks/b50-cold-8d5a71fc/` in the Intel
workspace. The private n-gram copy is temporary.

After installation, the standard 1,024-token padded benchmark with the
32K preset gave 260.89 tok/s prefill and 41.16 tok/s decode over
three warm repetitions. The warm-up and all three repetitions matched
the saved 48 output IDs.

### B50 MoE input reuse and shared expert tiles

We compared the installed `acb5d121` build with `1f05cc1d` using the
same [technical inputs](#reproducing-the-document-workload), 32K
preset and [isolated file procedure](#isolating-file-reads). This is
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS with 13,824 MiB of cache, resident
experts, XMX attention, greedy sampling, thinking off and 48 outputs.
Each process starts with the 40-token question alone. Cold refers to
the first full document after advising away the private n-gram copy.
Prefill excludes engine startup and processes the whole document on
each request without KV reuse.

#### Activation transfers and routing

Commit `f7f2ba6e` keeps mixer outputs contiguous in token order with
the stream injection factors after the hidden vectors. This avoids
unpacking into one vector per token and packing the same data again
for the next projection. Host normalization writes into a reusable
SYCL host USM buffer on devices supporting it. The largest such
buffer here is 8 MiB for 256 tokens, four streams and 2,048 FP32
elements per stream.

The MoE router uploads the hidden vectors once. While the device
input stays in place, the host selects experts independently for
each token, writing IDs and scales into disjoint slots. Gate, up and
shared projections then use the same device input. This removes one
2 MiB upload per MoE layer per full chunk, or 80 MiB for 40 layers.
On the scalar fallback the layer state still advances in token order.
The parallel residual updates only run after a complete batch.

Commit `1f05cc1d` uses 4 × 16 Q8_0 tiles on Battlemage G21 with
large GRFs. The shared experts and other eligible Q8_0 projections
reuse each weight across twice as many prompt tokens. The wide
256-lane reductions retain their original tiles. Routed experts
still use their packed IQ formats and the same FP32 reduction order.

#### Screening experiments

The following measurements used the 1,024-token padded question
after the standard 41-token warm-up. All 48 output IDs matched the
reference on each run. The two-run variants were exploratory.

| Variant | Run 1 tok/s | Run 2 tok/s | Run 3 tok/s |
| --- | ---: | ---: | ---: |
| Installed control | 258.22 | 258.26 | 258.95 |
| Fused routed gate, up and activation | 252.90 | 251.45 | |
| Width-specific 512 and 2,048 channel IQ kernels | 255.90 | 258.72 | |
| Larger Q8_0 tiles only on wide reductions | 256.94 | 257.53 | |
| Larger Q8_0 tiles only on four-row projections | 264.46 | 263.91 | |
| Packed mixer output and parallel residuals | 264.75 | 264.52 | |
| Transfer and routing changes in `f7f2ba6e` | 267.20 | 266.96 | 264.53 |
| Combined build `1f05cc1d` | 274.01 | 273.84 | 273.34 |

All 40 layers in this model use matching gate and up quantization
formats. A fused prototype evaluated two rows from each matrix per
subgroup and applied the activation before writing the intermediate
vector. Despite saving traffic it ran slower, so the two projections
remain separate. Holding the packed mixer, host USM and Q8_0 changes
fixed, a separate pair without the new routing and input reuse
reached 270.36 and 270.28 tok/s.

With separate [profiling builds](#profiling-routed-experts), the
Q8_0 matrices at the shared expert shapes (2,048 × 512 and
512 × 2,048) fell from a combined 149.24 to 108.61 µs per token.
This compares two runs each against the archived profile of the
installed build. Routed IQ kernel time was 938.63 µs per token,
compared with 922.23 before. Across all profiled projections the
totals were 2,867.43 and 2,853.36 respectively. These events exclude
activation transfers, host work and waits between projections.
The end-to-end gain includes the improved data path around MoE.

#### Long documents

Each length ran twice in independent processes. Each process
handled the question alone, then two full requests. Both cold 16K
requests read 566.68 MiB, and both cold 32K requests read 1,051.84
MiB. All repeats read zero bytes. The table uses length divided by
median prefill time and reports the median decode throughput for
the 47 steps after the first output.

| Inputs | Pass | A tok/s | B tok/s | Median tok/s | Median time | Decode tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16,384 | Cold | 256.25 | 255.95 | 256.10 | 63.975 s | 36.64 |
| 16,384 | Repeat | 256.26 | 256.09 | 256.17 | 63.957 s | 39.09 |
| 32,721 | Cold | 255.16 | 255.19 | 255.18 | 128.230 s | 37.50 |
| 32,721 | Repeat | 255.13 | 255.23 | 255.18 | 128.228 s | 39.22 |

We reran the control from cold before and after the candidate trials
at each length. The control had the same physical read volumes as the
candidate. Some initial control measurements overlapped low-priority
prototype compilation on the CPU. The final control ran without
compilation. Both controls were slower than every candidate trial at
the same length.

| Inputs | Control A tok/s | Control B tok/s | Control median tok/s | Candidate cold tok/s | Speedup | Time saved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 244.40 | 243.03 | 243.71 | 256.10 | +5.08% | 3.25 s |
| 32,721 | 239.68 | 242.35 | 241.01 | 255.18 | +5.88% | 7.54 s |

All eight full requests exceeded 250 input tok/s and reproduced the
384 archived output IDs. An earlier screening run at 32,721 inputs
gave 255.77 tok/s with 1,057.19 MiB read. We excluded it from the
paired measurements.

Each pair recorded 521 cache misses and retained all 1,907,236,864
bytes staged. Peak sampled VRAM was 14.27 GiB. All 737 interior
one-second samples indicated PL2. Median frequency was 1,933 MHz,
and each request averaged 70.00 W. Package and VRAM temperatures
peaked at 69 and 66 °C, with no thermal or PROCHOT events.

#### Numerical checks and sustained generation

The CPU suite passed 3/3 tests and the GPU suite passed 4/4 both
with and without oneTBB. The checker compares a 36-row Q8_0 fixture
against separate projections for batch sizes 4 through 256 and keeps
the 37-row fallback case. Both FP16 and both INT8 XMX checks passed.
The 770-token XMX fixture had a maximum absolute error of 0.000273
against the scalar model.

The 20/32, 2,048/48 and 4,096/48 full-model dumps matched all
31,784,960 reference FP32 logits byte for byte. The build without
oneTBB also matched the 4,096-input dump. The existing cache-state
difference on the synthetic 4,096-input server workload remains.
Both builds changed at output token 30 on the second request and
agreed on all 48 IDs when comparing corresponding passes. First and
second prefill rates were 253.17 and 256.10 on the control, 266.63
and 269.83 tok/s on the candidate.

The 41- and 256-token prompts reproduced their 48 output IDs with
median decode rates of 41.76 and 41.64 tok/s. The latter reached
236.50 tok/s prefill. The 62-token list request gave 41.496, 41.454
and 41.446 decode tok/s across three warm 512-output trials.

| Padded list with 16,384 inputs and 512 outputs | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Candidate first run | 268.17 | 37.48 |
| Control in consecutive comparison | 254.49 | 39.36 |
| Candidate in consecutive comparison | 265.86 | 39.03 |

Every list generation matched the 512 saved IDs. In the consecutive
comparison prefill improved by 4.5% and decode was 0.8% slower.
The two longer candidate trials show more decode variation than
the difference in this comparison. The document results describe
prefill for the measured corpus, with the model already loaded.
They do not establish an absolute device limit.

The engine SHA-256 is
`1120b5761a350774ea0500dbe7289f841ba92b3381f2f625664d165de76571a2`.
The previous engine and checker are in
`benchmarks/b50-moe-acb5d121/base-build/` on the Intel host.
The parent directory contains the raw measurements, scripts,
output IDs and source backup. We checked the temporary n-gram
copy against the original using SHA-256.

After installation the 1,024-token padded question with the 32K
preset reached 274.29 tok/s prefill and 41.24 tok/s decode over
three warm repetitions. The warm-up and all timed outputs matched
the 48 archived IDs. We removed the private n-gram copy.

### B50 expert IQ projection screening

We repeated the cold technical document benchmark on the installed
`b4b727b4` tree with the 32K preset. The first 16,384-input request
ran at 258.50 tok/s and the 32,721-input request at 254.55 tok/s.
The private n-gram shard accounted for 566.68 and 1,051.84 MiB of
reads respectively. Both reproduced the 48 reference output IDs.

We used the [same event profiling procedure](#profiling-routed-experts)
on the 1,024-token padded question. These two-run means include all
routed gate, up and down projections across 40 layers. The uninstrumented
control reached 278.97 tok/s over three warm runs (median).

| Experimental kernel | Routed IQ µs/input | Instrumented prefill tok/s |
| --- | ---: | ---: |
| Four rows, up to eight slots, SIMD32 | 934.06 | 264.45 |
| Precompute signed IQ3_S grids | 920.05 | 263.25 |
| Decode weights two rows at a time | 1,171.47 | 254.77 |
| Load all activations before decoding each row | 1,138.07 | 253.87 |
| Eight rows, up to eight slots | 5,411.31 | 122.48 |
| SIMD16 with two channel halves per lane | 994.17 | 263.52 |

Each entry reproduced all 48 output IDs in both trials. The signed
grid lookup saved little time and the other projections also ran
slightly faster during that trial. We kept the original grid.
A separate activation layout experiment and a two-row SIMD16 variant
changed the output IDs and were rejected. The logs and source
snapshots are under `benchmarks/b50-iq-b4b727b4/` on the Intel host.

#### Four-row reductions for the router and mixers

Commit `481c5c16` uses each input across four rows of the wide
Q8_0, F32 and BF16 projections on Battlemage G21 during prefill.
The eight 32-lane subgroups share at most 1 KiB of local memory.
One work-group barrier covers all the dots. Each output combines
the eight partial sums at distances four, two and one. A standalone
probe reproduced this order for all 256 random work-groups tested.
The single-token path and the fallback for odd row counts are unchanged.

The event profiles on the padded 1,024-token question gave these
two-run means, in µs per input across the model.

| Projection | Original | Four rows | Four rows with shared partial sums |
| --- | ---: | ---: | ---: |
| Q8_0 mixer, 8,192 × 260 | 297 | 237 | 186 |
| F32 MoE router, 2,048 × 256 | 61 | | 22 |

The Q6_K output projections in `b935513b` use the four-row,
eight-token dense tile. The 4,096 × 2,048 matrices fell from 104
to 72 µs per input in isolation. The checker now exercises even
and odd row counts, a final partial 256-lane stride, the full
mixer and router shapes, BF16 controls and tiled Q6_K.

The combined build passed the CPU (3/3) and GPU (4/4) suites,
including the 770-token XMX case. All 19,865,600 FP32 logits from
the 20/32 and 2,048/48 checks matched byte for byte. Three warm
1,024-token runs gave 287.81, 286.33 and 286.66 tok/s compared with
269.03, 270.03 and 273.51 on a second series with the installed engine.
The first cold 32,721-input document took 122.103 s (267.98 tok/s),
with 1,051.84 MiB read and all 48 output IDs matching. The two
installed controls took 128.543 and 128.500 seconds.

### B50 grouped IQ loads and device-resident mixer outputs

These results use the 32K preset, 13,824 MiB cache, resident experts,
XMX attention, greedy sampling and thinking off. We kept both
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS shards and the stock 70 W setting.

#### IQ and mixer comparisons

Commit `bdf04da6` checks the device input address before telling the
compiler that each grouped IQ activation load is 32-byte aligned.
The input width is a multiple of 256 floats. Each lane advances by
eight floats and reads one float8 through memcpy. Unaligned inputs
can use the generic path. The quantization tables and channel order
are unchanged. Commit `2a4d0cbd` specializes the Q8_0 mixer for its
256 input channels and keeps the general path for other ranks.

We timed three warm 1,024-token padded questions per build with event
profiling disabled. All nine requests reproduced the 48 reference IDs.
The last row used a prototype with the same fixed rank and stride.

| Build | Run 1 tok/s | Run 2 tok/s | Run 3 tok/s | Median tok/s |
| --- | ---: | ---: | ---: | ---: |
| Router, wide mixers and Q6_K | 285.72 | 286.10 | 286.31 | 286.10 |
| Also align grouped IQ reads | 288.12 | 288.34 | 288.10 | 288.12 |
| Also specialize the Q8_0 mixer rank | 290.91 | 291.64 | 291.48 | 291.48 |

Ten- and twelve-slot IQ groups took 936.64 and 940.68 µs per input
in the profiling builds. We kept eight slots. Splitting the float8
loads in half took 1,006.80 µs. Disabling large GRFs for the routed
kernel dropped instrumented prefill to 106.76 tok/s. Compacting
intermediate activations in expert order and restoring router order
at the down projection also failed to improve throughput.

#### Mixer transfers and causal attention

Commit `12b07c3c` tiles four key positions by eight query heads during
grouped prefill. The final partial tile reads a valid key for unused
lanes and only writes visible positions. Scores still accumulate in
FP32. The two FP16 probability terms for XMX remain unchanged.

Commit `df7dcb8c` swaps the roles of the mixer scratch buffers before
recurrent and MoE layers. The hidden vectors land directly in the
next projection's device input. The CPU still receives the injection
factors. If the batch cannot run, the scalar fallback downloads the
hidden vectors before processing the tokens in order. With 30
recurrent and 40 MoE blocks this saves 70 round trips of 2 MiB per
full chunk, or 280 MiB of combined transfers. Attention layers with
a host indexer still receive the full mixed vectors.

The screening runs below each used a fresh engine, a 41-token warm-up
and a 4,096-token padded question with 48 greedy outputs. All outputs
matched the reference for that cache state.

| Variant | Prefill tok/s |
| --- | ---: |
| Aligned IQ and fixed mixer rank | 289.05 |
| Also keep hidden vectors on the device | 292.10 |
| Also tile four keys, with host hidden vectors | 294.57 |
| Both changes | 298.72 |

#### Validation of `df7dcb8c`

The SYCL CPU suite passed 3/3 tests and the GPU suite passed 4/4.
Both FP16 and both INT8 XMX shapes passed. The 770-token XMX
case with eight heads per KV head and three full chunks had maximum
absolute error 0.000273 against the scalar model. The 20/32,
2,048/48 and 4,096/48 full-model dumps reproduced all 31,784,960
finite reference FP32 logits byte for byte.

The synthetic 4,096-token server case still changes at output 30
between the first and second requests in both engines. All 48 IDs
agreed when comparing corresponding passes. The control reached
266.62 and 269.45 tok/s, the candidate 292.85 and 297.15 tok/s.

On the 2,048-position preset, the 41- and 256-token prompts matched
all 48 IDs with median decode rates of 41.65 and 41.55 tok/s. The
256-token prompt reached 252.15 tok/s prefill. The 62-token list
request matched the 512 reference IDs and reached a median 41.39
decode tok/s across three warm runs. With that request padded to
16,384 tokens on the 32K preset, prefill took 55.229 s (296.65 tok/s)
and decode reached 37.35 tok/s with all 512 IDs matching. The padded
input has fewer distinct n-grams than the technical documents below.

#### Technical documents in cold and warm runs

We repeated the [isolated file test](#isolating-file-reads) twice
per length on the control (`b4b727b4`) and twice on `df7dcb8c`.
Each fresh engine first handled the 40-token question alone. We
excluded model loading and the warm-up from prefill. Cold means the
first document after evicting only the private n-gram file from the
page cache. The candidate then processed the entire document again
without KV reuse. Reads were 566.68 and 1,051.84 MiB for the cold
documents and zero for the warm repeats. The 32K test reserves room
for the 48 outputs in a 32,768-position context.

Rates below divide input tokens by the median elapsed time of the
two runs. The speedup compares cold requests.

| Input tokens | Control cold tok/s | Candidate cold tok/s | Candidate warm tok/s | Cold speedup | Seconds saved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 257.15 | 282.58 | 282.70 | +9.89% | 5.73 |
| 32,721 | 254.60 | 281.68 | 281.70 | +10.64% | 12.36 |

| Input tokens | Cold A tok/s | Warm A tok/s | Cold B tok/s | Warm B tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 282.57 | 282.66 | 282.59 | 282.73 |
| 32,721 | 281.68 | 281.73 | 281.67 | 281.68 |

All eight document requests exceeded 275 tok/s and reproduced all
384 expected output IDs. Cold median decode rates were 36.55 and
37.43 tok/s against 36.79 and 37.51 on the control. Warm candidate
decode rates were 39.03 and 39.20 tok/s. The results show a prefill
improvement on this corpus. They do not establish an absolute device
limit or a decode speedup.

Peak sampled VRAM was 14.27 GiB. Each pair reported 521 misses and
retained all 1,907,236,864 staged bytes. All 664 interior one-second
samples indicated PL2 with a median frequency of 1,917 MHz. Each
request averaged 70.00 W to two decimal places. Peak package and
VRAM temperatures were 69 and 66 °C, with no thermal or PROCHOT
events.

The installed engine SHA-256 is
`fd8bdb0bb64122867caa500c7ddbb870491deb4ed4bef6d66281805c020ad50f`.
The previous engine and checker are backed up in
`benchmarks/b50-iq-b4b727b4/base-build/` on the Intel host.
The parent directory contains the control and candidate sources,
run scripts, output IDs, profiles and telemetry.

The private n-gram shard matched the original by SHA-256 and was
removed after testing. After installation, the 1,024-token padded
question on the 32K preset reproduced the 48 reference IDs, with a
median 300.02 tok/s prefill and 41.59 tok/s decode over three warm runs.

### B50 single-token projections and MoE routing

We compared `31691144` with `ba5d7809` on the same Arc Pro B50 at
the stock 70 W limit. Both used the same two Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
shards, 13,824 MiB weight cache, preloaded experts, XMX attention,
greedy sampling and no thinking. We used the 2,048-position preset
except for the long-context tests.

A temporary profiling build timed projection events on the in-order
queue. The routed IQ kernels accounted for about 4.5 ms per token,
the two Q8 mixer projections for 3.5 ms and the Q6_K vocabulary
projection for 2.2 ms. Profiling itself slowed generation. We used
the event times to select experiments and disabled profiling for all
throughput comparisons. Reordering expert routes and fixing the IQ
projection dimensions gave no consistent gain.

* `584e28cf` and `eab9b5ca` use reusable host USM for single-token
  mixer, expert, attention and recurrent outputs. The host waits for
  the queue before reading the results. The projection checker compares
  device and host output bytes.
* `8ebb472f` specializes the common Q8_0, Q6_K, F32 and BF16 widths.
  The packed weights, lane assignments and FP32 accumulation order stay
  the same.
* `ba5d7809` interleaves four independent RMS sums and runs the cached
  MoE router directly on the mixer output. The host receives the router
  logits and injection factors together. The experts reuse the same
  hidden vector on the GPU. One subgroup computes the paired 2,048-wide
  Q8_0 gate and up rows and their SwiGLU product for the 512-channel
  shared expert. Uncached or unsupported shapes retain the fallback.

#### Decode measurements

The short tests used `python3 -m tools.sycl_decode_bench` with the
default question, `--pad-to 256`, and the 62-token list request with
`--tokens 512`. Each short test used two independent engine starts per
version, each with a full warm-up and three timed requests. The table
reports the median across all six timed requests. Decode rates exclude
the first output token and all prefill time. Prompt reuse was disabled.

| Input tokens | Output tokens | Control tok/s | Candidate tok/s | Change |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 48 | 41.70 | 44.62 | +7.0% |
| 256 | 48 | 41.97 | 44.41 | +5.8% |
| 62 | 512 | 41.51 | 44.32 | +6.8% |

For the sustained list request the two control medians were 41.642
and 41.406 tok/s. The two candidate medians were 44.334 and 44.264
tok/s. All runs reproduced the 512 reference IDs. The 41-token prompt
also matched all 48 IDs with `--no-xmx`, at 41.47 and 44.36 tok/s
respectively across three warm runs per build.

For longer contexts we padded the same list request with the repeated
sentence from the benchmark. Each engine first answered a short
request, then processed the full input with zero prompt reuse on the
32K preset. These are individual runs with synthetic padding. They
do not measure cold document throughput.

| Input tokens | Output tokens | Control decode tok/s | Candidate decode tok/s | Control prefill tok/s | Candidate prefill tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 512 | 38.17 | 42.32 | 292.60 | 296.71 |
| 32,257 | 512 | 38.37 | 42.10 | 293.22 | 293.59 |

All 512 IDs agreed at each length. The longer case uses 32,257 input
positions plus 511 decode steps to fill the 32,768-position context.
The first output comes from the last prefill position.

#### Validation and recovery

All three CPU and four GPU tests passed, including XMX attention.
The independent FP16 and INT8 matrix tests passed for both tile heights.
We compared finite FP32 logits from both executables at 20, 2,048 and
4,096 input tokens (32, 48 and 48 outputs). All 31,784,960 entries were
byte-identical. The known variation between the first and second server
requests on the synthetic 4,096-token case still starts at output 30 in
both builds. All 48 IDs matched between builds on each corresponding
pass.

The Intel workspace retains the previous engine and checker in
`benchmarks/b50-decode-31691144/base-build/`, alongside the control
sources, test logs, output IDs and profiling experiments in the parent
directory. The candidate engine SHA-256 is
`4f076fb16e99d16697e5ff5de39b8a948a510baeb3980ac7266e58fa57b601ab`.

After installation the default 41-token benchmark reproduced all
48 IDs at a median 44.97 decode tok/s across three warm runs.

### B50 two-row IQ decode

During single-token MoE decode, a 32-lane subgroup now computes two
adjacent output rows from the same expert. Each lane loads eight FP32
activations per block once and uses them in two independent sums.
Adjacent subgroups traverse rows of the same expert. The gate and up
projections share the token input across routes. The down projection
uses the activation for its own route.

The kernel reuses the IQ dot product from grouped prefill. Odd row
counts, unaligned inputs, single routes and devices without 32-lane
subgroups retain their previous paths. No weights are repacked and
the accumulation order within each row is unchanged. The projection
checker now compares eight permuted single-token routes against
independent projections for both shared and per-expert inputs.

#### Kernel selection

A temporary build timed SYCL events for the 120 routed IQ projections
per token (40 layers). We averaged the last 24 steps of each of three
48-output requests to exclude the prompt. Profiling adds overhead,
so the throughput tests below used separate, uninstrumented builds.

| Rows per subgroup | Gate and up µs/token | Down µs/token | Total IQ µs/token |
| --- | ---: | ---: | ---: |
| Original single row | 2,627 | 1,550 | 4,176 |
| One with vector loads and reordered groups | 2,584 | 1,510 | 4,094 |
| Two | 2,430 | 1,377 | 3,807 |
| Four | 2,479 | 1,423 | 3,902 |
| Eight | 3,275 | 1,321 | 4,596 |

Times are rounded independently. Two rows reduced measured IQ time by
8.8%. Separate builds fusing gate, up and SwiGLU reached 45.91 and
45.95 tok/s over 512 outputs. Neither showed a consistent gain over
two rows alone. A fixed-width down kernel failed exact IQ2_XXS parity
on the synthetic 512-channel fixture. We discarded those variants.

#### Sustained generation

On the same B50 at 70 W we compared the installed `f977beed` build
against `b5682700` with Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, the 2,048-position
preset, 13,824 MiB cache, resident experts, greedy decoding, thinking
disabled and XMX attention enabled. Each A/B round started a fresh
engine per build, warmed it with the full request, then measured
three runs without prompt reuse. Rates cover the 511 decode steps
after the first output. All outputs matched the same 512 reference IDs.

```bash
.venv/bin/python -m tools.sycl_decode_bench --tokens 512 --prompt \
  'Escribe una lista numerada del 1 al 500 con una fruta o verdura en cada línea. Se admiten repeticiones. Empieza por el número 1.'
```

| Build | Round A tok/s | Round B tok/s | Six-run median tok/s |
| --- | --- | --- | ---: |
| Control | 45.730, 45.210, 44.866 | 44.827, 44.628, 44.442 | 44.8465 |
| Two rows | 46.246, 46.076, 45.988 | 45.931, 45.870, 45.787 | 45.9595 |

The six-run median rose by 2.48%. Every candidate run exceeded 45 tok/s.

The 41- and 256-token prompts with 48 outputs reached 46.845 and
45.970 decode tok/s respectively, compared with 45.112 and 44.939 on
the control (three warm runs per build). Both reproduced all 48 IDs.

#### Equivalence and context length

All three CPU and four GPU tests passed, including XMX attention.
Both FP16 and both INT8 matrix shapes passed the standalone check.
The 20-, 2,048- and 4,096-token inputs reproduced all 31,784,960
archived FP32 logits byte for byte. The synthetic 4,096-token server
case still diverges at token 30 between its first and second requests
on both builds. Corresponding passes matched all 48 IDs.

We also ran the padded list prompt on the 32K preset after warming
the engine with the list request alone. Each input was processed in
full with zero prompt reuse. These are individual runs with repeated
text. The sustained target above applies to the 62-token prompt.

| Input tokens | Output tokens | Prefill tok/s | Decode tok/s | Matching IDs |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 512 | 296.70 | 42.31 | 512 |
| 32,257 | 512 | 294.19 | 42.41 | 512 |

The default 41-token prompt also matched all 48 IDs with XMX disabled
at a median 45.695 tok/s across three warm runs.

The Intel host keeps the stable engine and checker from `f977beed` in
`benchmarks/b50-iq-f977beed/base-build/`. The parent directory holds
the profiles, test logs, reference IDs and experimental builds. The
new engine SHA-256 is
`5f215fd11573a46a996fe64a7acde20d99cb3cd7a4f1de98d1e50d4dff274d79`.

### B50 dense projections and recurrent decode

We continued from `351cc3e2` with the same two GGUF shards, quantization,
13,824 MiB cache, resident experts, greedy sampling, thinking disabled,
XMX attention and the stock 70 W limit. We reused the list request and
timing convention from [two-row IQ decode](#b50-two-row-iq-decode).
Each 512-output request measures 511 decode steps after the first token.
The 62-token input uses the 2,048-position preset.

* `966173d3` shares each set of activations across four Q4_K, Q5_K or
  IQ4_XS rows. The Q6_K vocabulary projection retained its original
  kernel because four rows increased its measured GPU time.
* `109ba31a` pairs rank-256 Q8_0 mixer rows, loads both IQ3_S grid codes
  together and specializes 2,048-channel BF16 projections. The order of
  FP32 additions within each lane and across the subgroup stays unchanged.
* `e59e330f` reuses host USM for mixer normalization and small single-chunk
  readbacks. `5e5a6214` keeps the recurrent input on the in-order queue.
  Scratch buffers are sized before submitting either operation.
* `a55c6a4f` scores two keys per subgroup during tiled decode and packs
  sparse values during the score kernel. This removes a separate gather
  launch for each eligible layer without increasing the KV allocation.
* `0289af36` projects the cached shared expert gate alongside the 256
  F32 router rows. The shared scalar stays in device memory until the
  expert sum consumes it. The original projection remains available for
  other shapes and cache misses.
* `0b7b3220` uses two rows for Q4_K and Q5_K and keeps four for IQ4_XS.
  It also starts tiled attention scoring at 16 positions for decode.
* `897d42aa` keeps the best eight expert scores in descending order as
  the host visits the router outputs. Strict comparisons preserve the
  lower expert ID on ties. Dense kernels now use 32-bit block offsets
  when the entire matrix fits. Larger matrices retain full-width offsets.

Event profiling guided the kernel choices. Combining multiple subgroups
per work-group increased GPU time for both dense and IQ projections.
Separate Q8 scale storage, larger IQ3_S lookup tables and integer
reassociation of K-quant scales did not yield a consistent speedup.
Throughput measurements used builds without event profiling.

We rejected an interleaved two-row recurrent update despite 50.89 tok/s on the
41-token question. It failed the comparison between scalar steps and
batched recurrence. On the 20-token fixture, its maximum absolute
logit difference was 0.000386. The released kernel still updates one
state row per group. A separate prototype that handled the two rows
sequentially matched the short logits but reached 49.975 tok/s over
512 outputs, close to the single-row control at 49.929. Host builds
with AVX2 or AVX-512 changed the captured logits and were discarded.

#### Sustained decode measurements

For the list request we started a fresh engine per build in each round,
warmed it with one full request and timed three more. The table compares
the original control with the final build. Each build's second round
followed long-context tests. Every request reproduced the 512 reference IDs.

| Build | Round A tok/s | Round B tok/s | Six-run median tok/s |
| --- | --- | --- | ---: |
| `351cc3e2` | 47.136, 46.975, 46.485 | 45.599, 45.683, 45.738 | 46.1115 |
| `897d42aa` | 50.396, 50.299, 50.159 | 49.873, 50.102, 50.077 | 50.1305 |

The median rose by 8.72%. Across all 3,066 timed steps the new engine
averaged 50.15 tok/s. The two round medians were 50.299 and 50.077.
Five of the six requests exceeded 50 tok/s. One fell to 49.873.

For comparison, `0b7b3220` reached 50.719, 49.931 and 49.929 tok/s
in three rounds of three requests. Its nine-run median was 49.968.
The small difference between these two candidates is within the
observed run-to-run variation.

For 48 outputs, the 41- and 256-token prompts reached 50.830 and
50.435 tok/s respectively, up from 46.567 and 46.632 for the same three
warm requests. With XMX disabled, the 41-token prompt reached 49.983
tok/s. All three cases reproduced the archived token IDs.

#### Long-context checks

The long tests used the 32K preset with the same list request padded
with repeated text. Each context length used two engine starts. After
warming each engine with 48 outputs on the unpadded question, we ran
one full padded request on the first start and two on the second.
Every request processed its entire input. At 32,257 input tokens the
511 measured steps fill the 32,768 positions exactly.

| Input tokens | Decode runs in tok/s | Median decode tok/s | Median prefill tok/s | Matching IDs |
| ---: | --- | ---: | ---: | ---: |
| 16,384 | 46.495, 47.799, 47.864 | 47.799 | 295.14 | 1,536 / 1,536 |
| 32,257 | 46.347, 47.725, 47.737 | 47.725 | 294.18 | 1,536 / 1,536 |

The previous individual runs on the same inputs reached 42.31 and
42.41 decode tok/s. All six new runs exceeded 45 tok/s. These timings
apply to synthetic padding. Real documents can have different expert
routes and page-cache behavior.

To reproduce the inputs with the standard benchmark, use the list
prompt above with `--config docs/qwen4/sycl-b50-32k.json --tokens 512`
and `--pad-to 16384` or `--pad-to 32257`. The standard CLI warms up
with the entire padded request. The recorded long runs used only the
short question for warm-up.

#### Correctness and deployment

The three CPU and four GPU tests passed, including XMX attention.
Both FP16 shapes and both INT8 shapes passed the standalone matrix
check. The expanded projection checker covers odd mixer rows, the
257-row BF16 path and heights divisible by two but not four. The
20-, 2,048- and 4,096-token cases reproduced all 31,784,960 archived
FP32 logits byte for byte. The synthetic 4,096-token server case
still diverges at token 30 between its first and second requests on
both builds. Like-for-like requests matched all 48 IDs.

A separate host comparison against the previous partial sort checked
20,000 router inputs with random scores, ties and all-equal scores.
All selected IDs and normalized FP32 weights matched bit for bit.
The selector also rejected NaN and both infinities.

The Intel workspace retains the previous engine and checker in
`benchmarks/b50-decode-351cc3e2/base-build/`. The parent directory holds
the profiles, test logs, recorded tokens and experimental builds. The
validated engine SHA-256 is
`714d94e0d9a7b1a39a132d415152e2fc592f06ea7089c6f215d5e5cd52865921`.
