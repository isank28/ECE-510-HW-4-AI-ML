# ResNet-18 Profiling Analysis

## Top-5 Layers by MAC Count

| Rank | Layer Name | Total MACs | Total Parameters |
|---|---|---|---|
| 1 | Conv2d: 1-1 | 118,013,952 | 9,408 |
| 2 | Conv2d: 3-42 | 115,605,504 | 2,359,296 |
| 3 | Conv2d: 3-46 | 115,605,504 | 2,359,296 |
| 4 | Conv2d: 3-49 | 115,605,504 | 2,359,296 |
| 5 | Conv2d: 3-29 | 115,605,504 | 589,824 |

> **Note on ties:** Ranks 2–5 are all tied at exactly 115,605,504 MACs — there is no real distinction among them. Ranks are numbered 1 to 5 sequentially for readability. The only true #1 is Conv2d: 1-1 (conv1) at 118,013,952 MACs.
>
> When these tied layers appeared in earlier drafts without the "T" notation [referring 2,3 and 4], the only parameter considered to order them was **Total Parameters** (descending). That is an arbitrary choice — any ordering among tied layers would be equally valid since their MAC counts are identical.

---

## Arithmetic Intensity — Most MAC-Intensive Layer: conv1

### Layer Details

- **Layer:** layer1.conv1
- **Operation:** 7×7 Convolution, 3 input channels → 64 output channels
- **Input:** 3 × 224 × 224
- **Output:** 64 × 112 × 112
- **MACs:** 118,013,952

### Weight Memory

- **Weights:** 64 × 3 × 7 × 7 = 9,408 parameters
- **Weight bytes:** 9,408 × 4 = **37,632 bytes**

### Activation Memory

- **Input activation:** 3 × 224 × 224 × 4 bytes = **602,112 bytes**
- **Output activation:** 64 × 112 × 112 × 4 bytes = **3,211,264 bytes**
- **Total activation memory:** 602,112 + 3,211,264 = **3,813,376 bytes**

### Arithmetic Intensity Calculation

Assuming all weights and activations are loaded from DRAM with no reuse:

```
AI = (2 × MACs) / (weight bytes + activation bytes)
   = (2 × 118,013,952) / (37,632 + 3,813,376)
   = 236,027,904 / 3,851,008
   = 61.29 FLOP/byte
```

### Interpretation

**Arithmetic Intensity: 61.29 FLOP/byte**

This is **very high** compared to the CMAN simple network (0.50 FLOP/byte). The reason:

- In a 3-layer FC network (from CMAN), each MAC only sees 1 weight and 1 activation byte → memory dominates.
- In a Conv2d layer with 7×7 kernels, each weight is **reused 112² = 12,544 times** across the spatial dimensions of the input. The weights are small (37,632 bytes) but drive massive computation (236M FLOPs).

**The convolutional layer is extremely compute-bound.** A GPU can execute many MACs per weight byte fetched, making this layer very efficient on modern hardware.

| Metric | Conv2d (conv1) | FC Network (CMAN) |
|---|---|---|
| **AI** | 61.29 FLOP/byte | 0.50 FLOP/byte |
| **Bottleneck** | Compute-bound | Memory-bound |
| **Weight reuse** | 12,544× per kernel | 1× per connection |

This demonstrates why **convolutions dominate modern AI architectures** — weight reuse via spatial sliding makes them far more memory-efficient than fully connected layers, enabling much larger models to fit within practical memory and bandwidth constraints.
