"""Offline verification of modern GenAI mechanics (no API keys, standard library only).

Checks:
  1. KV-cache sizing and GQA / MLA savings
  2. GRPO group-relative advantage normalization
  3. Speculative decoding expected tokens per step
  4. Prompt-cache cost math
  5. MoE active-vs-total parameter ratio and weight memory
  6. Best-of-N success probability with a perfect verifier
  7. LoRA trainable-parameter count

Run:  python starter-templates/07_verify_modern_genai_concepts.py
"""

import math
import statistics
import sys

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition)))
    status = "PASS" if condition else "FAIL"
    print("[" + status + "] " + name + (" - " + detail if detail else ""))


def kv_cache_bytes(layers, kv_heads, head_dim, seq_len, batch=1, bytes_per_elem=2):
    """M_KV = 2 * L * n_kv * d_head * S * B * b"""
    return 2 * layers * kv_heads * head_dim * seq_len * batch * bytes_per_elem


def mla_cache_bytes(layers, d_c, d_r, seq_len, batch=1, bytes_per_elem=2):
    """MLA stores one latent (d_c) plus a RoPE key part (d_r) per token per layer."""
    return layers * (d_c + d_r) * seq_len * batch * bytes_per_elem


def grpo_advantages(rewards, eps=1e-8):
    mean = statistics.fmean(rewards)
    std = statistics.pstdev(rewards)
    return [(r - mean) / (std + eps) for r in rewards]


def speculative_expected_tokens(alpha, k):
    """E[tokens per step] = (1 - alpha^(k+1)) / (1 - alpha)."""
    if alpha >= 1.0:
        return float(k + 1)
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def prompt_cost(tokens, cached_fraction, price_in, cached_discount, out_tokens, price_out):
    uncached = tokens * (1 - cached_fraction) * price_in
    cached = tokens * cached_fraction * cached_discount * price_in
    return uncached + cached + out_tokens * price_out


def best_of_n(p, n):
    return 1 - (1 - p) ** n


def lora_params(d_in, d_out, r):
    return r * (d_in + d_out)


def gib(x):
    return "%.3f GiB" % (x / 2 ** 30)


def main():
    # 1. KV cache: L=32, 8 KV heads, d=128, S=8192, B=1, FP16
    gqa = kv_cache_bytes(32, 8, 128, 8192)
    check("KV cache GQA 8k FP16 is 1 GiB", gqa == 2 ** 30, gib(gqa))
    mha = kv_cache_bytes(32, 32, 128, 8192)
    check("MHA (32 KV heads) cache is 4x GQA (8 KV heads)", mha == 4 * gqa)
    fp8 = kv_cache_bytes(32, 8, 128, 8192, bytes_per_elem=1)
    check("FP8 KV cache halves FP16 KV cache", fp8 * 2 == gqa)
    batch16 = kv_cache_bytes(32, 8, 128, 8192, batch=16)
    check("16 concurrent 8k sequences need 16 GiB", batch16 == 16 * 2 ** 30)
    # MLA example dims (DeepSeek-V3 style): d_c=512, d_r=64 -> 576 elements per token per layer
    mla = mla_cache_bytes(61, 512, 64, 8192)
    mha_equiv = kv_cache_bytes(61, 128, 128, 8192)
    check("MLA cache far smaller than MHA-equivalent cache", mla < mha_equiv / 10,
          "MLA %.1f MiB vs MHA %.1f MiB" % (mla / 2 ** 20, mha_equiv / 2 ** 20))

    # 2. GRPO advantages
    adv = grpo_advantages([1, 0, 1, 0])
    check("GRPO advantages sum to ~0", abs(sum(adv)) < 1e-6, str([round(a, 3) for a in adv]))
    check("GRPO: correct samples positive, wrong negative", adv[0] > 0 and adv[1] < 0)
    same = grpo_advantages([1, 1, 1, 1])
    check("GRPO: all-equal rewards give zero advantages", all(abs(a) < 1e-6 for a in same))

    # 3. Speculative decoding
    e = speculative_expected_tokens(0.8, 4)
    check("Speculative E[tokens] alpha=0.8, k=4", math.isclose(e, (1 - 0.8 ** 5) / 0.2), "%.4f" % e)
    check("Speculative E[tokens] within [1, k+1]", 1 <= e <= 5)
    check("Speculative alpha=0 gives 1 token per step", speculative_expected_tokens(0.0, 4) == 1.0)
    check("Speculative alpha=1 gives k+1 tokens per step", speculative_expected_tokens(1.0, 4) == 5.0)
    check("Higher acceptance never decreases expected tokens",
          speculative_expected_tokens(0.9, 4) > speculative_expected_tokens(0.5, 4))

    # 4. Prompt caching (illustrative prices per token)
    full = prompt_cost(10000, 0.0, 1e-6, 0.1, 500, 3e-6)
    cached = prompt_cost(10000, 0.9, 1e-6, 0.1, 500, 3e-6)
    expected_input = 10000 * 0.1 * 1e-6 + 10000 * 0.9 * 0.1 * 1e-6
    check("Prompt-cache cost formula", math.isclose(cached, expected_input + 500 * 3e-6),
          "uncached %.5f vs 90%% cached %.5f (relative units)" % (full, cached))
    check("Caching reduces cost when discount < 1", cached < full)

    # 5. MoE
    total, active = 30e9, 3e9
    check("MoE active ratio 30B-A3B = 0.1", math.isclose(active / total, 0.1))
    bf16_gb = total * 16 / 8 / 1e9
    int4_gb = total * 4 / 8 / 1e9
    check("30B MoE weights ~60 GB BF16, ~15 GB INT4", math.isclose(bf16_gb, 60) and math.isclose(int4_gb, 15))
    check("MoE memory depends on total, not active params", bf16_gb > active * 16 / 8 / 1e9)

    # 6. Best-of-N
    check("Best-of-1 equals p", math.isclose(best_of_n(0.3, 1), 0.3))
    check("Best-of-N increases with N", best_of_n(0.3, 5) > best_of_n(0.3, 2))
    check("Best-of-5 for p=0.3", math.isclose(best_of_n(0.3, 5), 1 - 0.7 ** 5), "%.4f" % best_of_n(0.3, 5))

    # 7. LoRA parameter count for a 4096x4096 projection, r=16
    lp = lora_params(4096, 4096, 16)
    check("LoRA r=16 on 4096x4096 trains 131,072 params (<1% of full)",
          lp == 131072 and lp / (4096 * 4096) < 0.01, "%.4f%%" % (100 * lp / (4096 * 4096)))

    passed = sum(ok for _, ok in RESULTS)
    print("\n%d/%d checks passed" % (passed, len(RESULTS)))
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())

