# PackServe — Workload Characterization

## Production Workload

The paper analyzes approximately 10.1 million inference requests spanning 14 models over 14 days.

### Key Observations

| Metric | Observation |
|---|---|
| Input/output token volume ratio | Approximately 192:1 |
| Cached input token fraction | 77.7% |
| Aggregate request duration spent in decode | 78.4% |
| Median instance concurrency | 0.76 requests |
| Median TTFT improvement in highest versus lowest cache-reuse group | 66.2% lower |

## Interpretation

### 1. Agentic workloads exhibit substantial prefix reuse

Agentic interactions frequently carry forward system instructions, tool context, and conversation history.

This creates opportunities to reuse existing KV-cache entries and reduce redundant prefill computation.

### 2. Input-token-heavy does not imply prefill-time-heavy

Although input tokens vastly outnumber output tokens, decode can dominate elapsed request duration.

Contributing factors include:

- Parallel execution of prefill operations.
- KV-cache reuse reducing new prefill work.
- Sequential autoregressive token generation during decode.

### 3. Low concurrency suggests opportunities for consolidation

Low observed instance concurrency suggests that requests may be spread across more serving capacity than necessary.

Consolidating compatible workloads can improve GPU efficiency, provided latency and memory constraints are respected.

## Worked Example

Assume:

- Input tokens: 192,000
- Output tokens: 1,000
- Cached input fraction: 77.7%

New input tokens requiring prefill computation:

$$[192{,}000(1-0.777)=42{,}816]$$

Thus, 149,184 input tokens can be reused, assuming their cached KV entries remain available.

**Important:** A 77.7% reduction in newly processed input tokens does not imply an equivalent reduction in prefill latency.

## Engineering Takeaway

Workload characterization should measure token distributions, cache reuse, phase-specific execution times, concurrency, and latency SLOs rather than relying solely on request counts.  

## Mathematical Foundations of KV-Cache Reuse in Agentic Sessions

### 1. Context Growth in Agentic Workloads

Unlike independent LLM requests, agentic workloads typically consist of successive LLM invocations interleaved with tool execution. Each invocation incorporates previous context, generated responses and tool outputs.

Consider a simplified agentic session where:

- $L_0$ = initial input context length
- $\Delta$ = additional context appended between successive invocations
- $n$ = total number of LLM invocations
- $L_i$ = input context length of invocation $i$

Assuming a constant context increment and append-only context growth:

$$
L_i=L_0+(i-1)\Delta
$$

### 2. Cumulative Prefill Token Volume Without KV-Cache Reuse

Without KV-cache reuse, each invocation must process its entire input context.

The cumulative number of input tokens requiring fresh prefill is:

$$
N_{\text{no reuse}}=
\sum_{i=1}^{n}[L_0+(i-1)\Delta]
$$

Separating the two components:

$$
N_{\text{no reuse}}=
nL_0+\Delta\sum_{i=1}^{n}(i-1)
$$

Expanding the summation:

$$
N_{\text{no reuse}}=
nL_0+\Delta[0+1+2+\cdots+(n-1)]
$$

Using the arithmetic progression identity:

$$
\sum_{k=0}^{n-1}k=\frac{n(n-1)}{2}
$$

We obtain:

$$
\boxed{
N_{\text{no reuse}}=
nL_0+\frac{\Delta n(n-1)}{2}
}
$$

For fixed positive $\Delta$, cumulative fresh prefill token volume grows quadratically with the number of invocations:

$$
N_{\text{no reuse}}\in\Theta(n^2)
$$

### 3. Cumulative Prefill Token Volume With Perfect KV-Cache Reuse

With perfect prefix-cache reuse, the initial context is processed only once. Each subsequent invocation requires fresh prefill of only the newly appended context.

Assuming exact prefix matching, sufficient cache capacity and no eviction:

$$
N_{\text{reuse}}=
L_0+\sum_{i=2}^{n}\Delta
$$

Since there are $n-1$ subsequent invocations:

$$
\boxed{
N_{\text{reuse}}=L_0+(n-1)\Delta
}
$$

For fixed positive $\Delta$, cumulative fresh prefill token volume grows linearly:

$$
N_{\text{reuse}}\in\Theta(n)
$$

### 4. Quantifying the Benefits of KV-Cache Reuse

The number of tokens for which redundant prefill is avoided is:

$$
N_{\text{saved}}=
N_{\text{no reuse}}-N_{\text{reuse}}
$$

Substituting the derived expressions:

$$
N_{\text{saved}}=
nL_0+\frac{\Delta n(n-1)}{2}
-L_0-(n-1)\Delta
$$

Simplifying:

$$
\boxed{
N_{\text{saved}}=
(n-1)\left[L_0+\frac{\Delta(n-2)}{2}\right]
}
$$

The percentage reduction in fresh prefill token volume is:

$$
R=
\left(
1-\frac{L_0+(n-1)\Delta}
{nL_0+\frac{\Delta n(n-1)}{2}}
\right)\times100
$$

### 5. Numerical Example

Assume:

- Initial context length: 10,000 tokens
- Context increment: 5,000 tokens per invocation

| Invocations | Without reuse | With reuse | Reduction |
|---:|---:|---:|---:|
| 1 | 10,000 | 10,000 | 0% |
| 4 | 70,000 | 25,000 | 64.29% |
| 10 | 325,000 | 55,000 | 83.08% |
| 20 | 1,150,000 | 105,000 | 90.87% |
| 100 | 25,750,000 | 505,000 | 98.04% |

The benefit of KV-cache reuse becomes increasingly pronounced as the agentic session grows longer.

### 6. Architectural Implications

Conventional load balancing primarily considers the current load on each inference instance. However, instances with similar available capacity may incur substantially different computational costs when processing the same incoming request because of differences in cached prefixes.

For example:

| Metric | Instance A | Instance B |
|---|---:|---:|
| Active requests | 12 | 2 |
| Incoming context length | 60K | 60K |
| Reusable cached prefix | 55K | 0 |
| Tokens requiring fresh prefill | 5K | 60K |

Although Instance B is less loaded, placing the request there requires processing 12 times as many fresh prefill tokens.

This motivates cache-aware request scheduling rather than scheduling based exclusively on instance load. However, cache locality must also be balanced against capacity constraints, queueing delays and latency objectives.

### 7. Important Distinction: Token Volume vs. Computational Complexity

The preceding derivations quantify fresh prefill token volume, not actual FLOPs or GPU execution time.

Even with perfect KV-cache reuse, newly appended tokens must attend to preceding cached tokens. KV-cache reuse avoids recomputing cached key-value representations but does not eliminate attention over the cached context.

Consequently, linear growth in fresh prefill token volume does not imply linear growth in cumulative prefill computational complexity.

This distinction motivates the mathematical prefill performance model developed in [03-performance-model.md](03-performance-model.md).

### Key Takeaway

For agentic sessions with progressively growing contexts, perfect KV-cache reuse reduces cumulative fresh prefill token volume from quadratic to linear growth with respect to the number of LLM invocations.

Preserving cache locality is therefore a fundamental resource-efficiency consideration in agentic LLM serving.

*These derivations are supplementary first-principles analysis developed during the PackServe mastery review, rather than equations reproduced directly from the paper.*

