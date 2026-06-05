# extractor.py

This module is the core of the reranking pipeline. It extracts the three selectivity matrices
(`Δ_t`, `B_t`, `C_t`) from Mamba's `x_proj` linear projection layer without ever running the
selective scan. A `register_forward_hook` intercepts the output of `x_proj` mid-forward-pass and
immediately aborts execution via `StopForwardException`, guaranteeing that no hidden-state
computation (`mamba_inner_fn`, ZOH discretization, or `y_t = C_t · h_t`) ever occurs. The
extracted tensors are split, optionally softplus-activated, and mean-pooled over document-span
tokens only (i.e., tokens after the separator). The resulting scalar scores per matrix are
averaged across a configurable set of Mamba layers and returned as a dict ready for fusion.

---

## `StopForwardException`

A sentinel exception used exclusively to halt the HuggingFace forward pass at the exact moment
the deepest monitored `x_proj` layer fires its hook. It carries no payload.

**Line-by-line notes**

- Inherits from `Exception` (not `RuntimeError`) so it cannot be accidentally caught by
  PyTorch's internal error handlers that match only `RuntimeError`.

---

## `_make_capture_hook()`

```python
def _make_capture_hook(storage, layer_idx, raise_after):
    def hook(module, inputs, output):
        storage[layer_idx] = output.detach()
        if raise_after:
            raise StopForwardException
```

A closure factory that creates a `register_forward_hook`-compatible callable. The returned
`hook` captures the raw output of a single `x_proj` layer and optionally aborts the entire
forward pass.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `storage` | `dict` | Mutable dict shared across all hooks; keyed by `layer_idx`. |
| `layer_idx` | `int` | Index of the Mamba layer being monitored; used as the storage key. |
| `raise_after` | `bool` | If `True`, raises `StopForwardException` after storing. Should be `True` only for the deepest (highest-index) monitored layer. |

**Returns** — a `hook(module, inputs, output)` callable.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `storage[layer_idx] = output.detach()` | `.detach()` prevents the captured tensor from holding a reference to the autograd graph, reducing memory and ensuring `torch.no_grad()` semantics are preserved even if the caller forgets the context manager. |
| `if raise_after: raise StopForwardException` | Aborting via exception is the only reliable mechanism to stop a HuggingFace `forward()` mid-execution; a return value of `None` from a hook does not halt the pass. |

---

## `split_x_proj()`

```python
def split_x_proj(x_proj_out, dt_rank, d_state):
    dt_raw, b_t, c_t = torch.split(x_proj_out, [dt_rank, d_state, d_state], dim=-1)
    delta_t = F.softplus(dt_raw)
    return delta_t, b_t, c_t
```

Splits the raw `x_proj` output tensor along its last dimension into the three selectivity
components and applies the softplus activation to the raw time-step values to obtain `Δ_t`.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `x_proj_out` | `torch.Tensor` shape `(batch, seq_len, dt_rank + 2·d_state)` | Raw output of the `x_proj` linear layer. |
| `dt_rank` | `int` | Width of the `Δ_t` slice; typically `ceil(hidden_size / 16)`. |
| `d_state` | `int` | Width of each of the `B_t` and `C_t` slices; equal to `cfg.state_size`. |

**Returns** — `(delta_t, b_t, c_t)`, each a `torch.Tensor` of shape
`(batch, seq_len, respective_rank_or_state)`.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `torch.split(..., [dt_rank, d_state, d_state], dim=-1)` | `torch.split` with a list of sizes (not a single integer) performs an unequal split, matching the layout Mamba's `x_proj` writes: `[dt_raw | B_t | C_t]` packed contiguously. Splitting on `dim=-1` is safe for any batch size or sequence length. |
| `F.softplus(dt_raw)` | Mamba's original code applies `softplus` to ensure `Δ_t > 0` (a positive time step is required for the discretization to be stable). Here discretization is never performed, but the activation is retained so pooled `Δ_t` values remain interpretable as positive selectivity magnitudes. This is **pre-discretization**: no ZOH `B̄_t` or `Ā_t` is computed. |

---

## `pool_document_span()`

```python
def pool_document_span(delta, b_t, c_t, sep_pos):
    seq_len = delta.shape[1]
    start = sep_pos + 1
    if start >= seq_len:
        start = max(0, seq_len - 1)
    span = slice(start, seq_len)
    pooled_delta = delta[:, span, :].mean(dim=1)
    pooled_b = b_t[:, span, :].mean(dim=1)
    pooled_c = c_t[:, span, :].mean(dim=1)
    score_delta = pooled_delta.mean().item()
    score_b = pooled_b.norm().item()
    score_c = pooled_c.norm().item()
    return score_delta, score_b, score_c
```

Restricts pooling to the document portion of the sequence (tokens after the separator) and
reduces each matrix to a single scalar score. Query tokens are entirely excluded, so the score
reflects only how the document activates each selectivity matrix given the query context.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `delta` | `Tensor (batch, seq_len, dt_rank)` | Softplus-activated time-step matrix. |
| `b_t` | `Tensor (batch, seq_len, d_state)` | Input-selection matrix (continuous, pre-discretization). |
| `c_t` | `Tensor (batch, seq_len, d_state)` | Output-selection matrix (continuous, pre-discretization). |
| `sep_pos` | `int` | Token index of the separator (`<|endoftext|>`); document span begins at `sep_pos + 1`. |

**Returns** — `(score_delta, score_b, score_c)` — three Python `float` scalars.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `start = sep_pos + 1` | The separator token itself is excluded from the document span (it encodes the boundary, not document content). |
| `if start >= seq_len: start = max(0, seq_len - 1)` | Defensive guard: if the separator is at or beyond the last token (e.g., a truncated sequence), fall back to a single-token window at the last position rather than producing an empty slice, which would cause a NaN mean. |
| `delta[:, span, :].mean(dim=1)` | Mean-pooling over the sequence dimension (`dim=1`) produces one vector per batch item of shape `(batch, dt_rank)`. This is a standard choice that is parameter-free and robust to variable document lengths. |
| `pooled_delta.mean().item()` | A second mean collapses the `dt_rank` dimension to a scalar. Using arithmetic mean across the rank dimension treats all time-step channels equally. `.item()` converts to a Python float, detaching from any residual autograd state. |
| `pooled_b.norm().item()` | L2 norm is used for `B_t` and `C_t` instead of a second mean because these matrices act as selection filters whose magnitude (not sign) encodes selectivity strength. Norm captures the overall activation energy of the filter. |

---

## `_resolve_device()`

Internal helper that normalises a `device` argument (string `"auto"`, `torch.device`, or
`None`) to a concrete `torch.device`. When `"auto"` is passed it selects CUDA if available,
MPS on Apple Silicon, or CPU otherwise.

---

## `_default_layer_indices()`

```python
def _default_layer_indices(num_layers):
    raw = [num_layers // 3, num_layers // 2, 2 * num_layers // 3]
    return sorted({max(0, min(num_layers - 1, idx)) for idx in raw})
```

Computes a balanced three-layer sample (early, middle, late) from the full Mamba stack when
the caller does not specify `layer_indices` explicitly.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `num_layers` | `int` | Total number of Mamba mixer layers in the model. |

**Returns** — sorted `list[int]` of at most 3 unique, clamped layer indices.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `[num_layers // 3, num_layers // 2, 2 * num_layers // 3]` | Integer-division thirds give a coarse but reproducible spread across the depth of the network, sampling early, middle, and late representations. |
| `{max(0, min(num_layers - 1, idx)) for idx in raw}` | Set comprehension deduplicates (e.g., if `num_layers=2` all three values collapse) and `max/min` clamps to valid indices. |
| `sorted(...)` | Deterministic ordering ensures hooks are registered and results are accumulated in ascending layer order, which matters for reproducibility and debugging. |

---

## `MambaProjectionExtractor`

The main class. It owns the model, tokenizer, and hook lifecycle. It exposes three levels of
API: low-level `_capture()` → `score_input_ids()` → high-level `score_pair()`.

### `__init__()`

```python
def __init__(self, model, tokenizer=None, *, layer_indices=None, max_length=512,
             separator="<|endoftext|>", device=None):
    self.dt_rank = math.ceil(cfg.hidden_size / 16) if time_step_rank == "auto" else int(time_step_rank)
    self.d_state = int(cfg.state_size)
    self.layer_indices = _default_layer_indices(self.num_layers) if layer_indices is None else list(layer_indices)
    model.config.use_cache = False
    model.eval()
```

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `model` | `MambaForCausalLM` | A HuggingFace Mamba model already loaded on the target device. |
| `tokenizer` | optional | HuggingFace tokenizer matching the model vocabulary. |
| `layer_indices` | `list[int]` or `None` | Which Mamba layers to monitor; defaults to `_default_layer_indices`. |
| `max_length` | `int` | Maximum token length; sequences are truncated to this value. |
| `separator` | `str` | Token string separating query from document in the input. |
| `device` | `str` / `torch.device` / `None` | Target device; resolved via `_resolve_device`. |

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `math.ceil(cfg.hidden_size / 16)` | This mirrors Mamba's own `dt_rank = "auto"` logic in the original paper: rank is set to `ceil(d_model / 16)`. Reading it from config avoids hardcoding and handles different model sizes automatically. |
| `int(cfg.state_size)` | `state_size` (aliased `d_state` in some configs) is read directly from the model config rather than being a constructor argument, preventing mismatches between the split sizes and the actual projection weights. |
| `model.config.use_cache = False` | Disables KV-cache at the config level (in addition to passing `use_cache=False` at call time) as a belt-and-suspenders measure, since some HuggingFace versions ignore the call-time argument when the config disagrees. |
| `model.eval()` | Switches BatchNorm/Dropout to inference mode. Combined with `torch.no_grad()` on all scoring methods, this ensures no gradient accumulation or stochastic behaviour. |

---

### `from_pretrained()`

Class method that loads a `MambaForCausalLM` and its tokenizer from a HuggingFace model name
or local path and returns a fully initialised `MambaProjectionExtractor`. Accepts `dtype` as a
string (`"float32"`, `"float16"`, `"bfloat16"`) for memory-efficient loading.

---

### `reset_peak_memory()` / `peak_memory_mb()`

Thin wrappers around `torch.cuda.reset_peak_memory_stats()` and
`torch.cuda.max_memory_allocated()`. Used by benchmarking scripts to measure GPU memory
footprint of a scoring pass.

---

### `tokenize()`

Formats `"{query} {separator} {document}"`, tokenises with padding disabled and truncation to
`max_length`, and returns `input_ids` on the correct device.

---

### `_find_sep()`

Scans `input_ids` for the first occurrence of the separator token ID and returns its position.
Raises `ValueError` if the separator is absent (e.g., the document was so long it was truncated
past the separator).

---

### `_capture()`

```python
@torch.no_grad()
def _capture(self, input_ids):
    storage = {}
    handles = []
    deepest = max(self.layer_indices)
    for idx in self.layer_indices:
        x_proj = self.model.backbone.layers[idx].mixer.x_proj
        handle = x_proj.register_forward_hook(
            _make_capture_hook(storage, idx, raise_after=(idx == deepest))
        )
        handles.append(handle)
    try:
        self.model(input_ids, use_cache=False)
    except StopForwardException:
        pass
    finally:
        for handle in handles:
            handle.remove()
    if not storage:
        raise RuntimeError("x_proj hook never fired...")
    return storage
```

Registers hooks on all monitored `x_proj` layers, runs the forward pass until the deepest hook
fires and aborts, then removes all hooks unconditionally. Returns the raw `x_proj` output
tensors keyed by layer index.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `deepest = max(self.layer_indices)` | Only the deepest layer raises `StopForwardException`; earlier layers silently store their output and allow the pass to continue. This means all requested layers fire exactly once per call, even if they are not executed in ascending order (HuggingFace always runs layers 0→N). |
| `self.model.backbone.layers[idx].mixer.x_proj` | The attribute path is specific to HuggingFace's `MambaForCausalLM` eager implementation. `backbone` is the `MambaModel`, `layers[idx]` is a `MambaBlock`, `mixer` is the `MambaMixer`, and `x_proj` is the `nn.Linear` that produces the stacked `[dt_raw, B_t, C_t]` projection. |
| `finally: handle.remove()` | Hooks are removed in the `finally` block so they are always cleaned up even if an unexpected exception (not `StopForwardException`) propagates. Leaving stale hooks attached would corrupt subsequent calls. |
| `if not storage: raise RuntimeError(...)` | Sanity check: if the model architecture changed and `x_proj` no longer exists at the expected path, the hook silently never fires. The explicit check surfaces this as a clear error rather than returning empty/default scores. |

---

### `score_input_ids()`

```python
@torch.no_grad()
def score_input_ids(self, input_ids, sep_pos=None):
    storage = self._capture(input_ids)
    delta_scores, b_scores, c_scores = [], [], []
    for idx in self.layer_indices:
        delta, b_t, c_t = split_x_proj(storage[idx], self.dt_rank, self.d_state)
        s_delta, s_b, s_c = pool_document_span(delta, b_t, c_t, sep_pos)
        delta_scores.append(s_delta); b_scores.append(s_b); c_scores.append(s_c)
    n = len(self.layer_indices)
    return {"delta": sum(delta_scores)/n, "B": sum(b_scores)/n, "C": sum(c_scores)/n}
```

Orchestrates capture, splitting, and pooling for a pre-tokenised input and returns a dict of
three averaged scalar scores.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `input_ids` | `torch.Tensor (1, seq_len)` | Already-tokenised input on the target device. |
| `sep_pos` | `int` or `None` | Separator position; if `None`, `_find_sep` is called internally. |

**Returns** — `{"delta": float, "B": float, "C": float}`.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `for idx in self.layer_indices` | Iterates in the order provided by `_default_layer_indices` (ascending). Each layer produces independent scores; there is no cross-layer interaction. |
| `sum(delta_scores)/n` | Simple arithmetic mean across layers. This treats all monitored depths equally; a weighted average could be explored as an ablation but is not the default. |

---

### `score_pair()`

High-level convenience method. Accepts raw `query` and `document` strings, calls `tokenize()`
and `_find_sep()`, then delegates to `score_input_ids()`. Returns the same `{"delta", "B",
"C"}` dict.
