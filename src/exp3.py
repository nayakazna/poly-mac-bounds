import json
import random

import numpy as np

from gf import GF2n, GF2nVec

TAG_BITS = [4, 6, 8, 10, 12]
MODIFIED_BLOCKS = [1, 2, 3, 4, 5, 6]
MC_SAMPLES = 2_000_000
PRIME = 65521
RANDOM_DELTA_SAMPLES = 40
BEST_OF_CANDIDATES = 500


def f2_nullspace(rows, num_vars):
    pivots = {}
    for row in rows:
        for col, pivot_row in pivots.items():
            if (row >> col) & 1:
                row ^= pivot_row
        if row:
            col = row.bit_length() - 1
            for other in list(pivots):
                if (pivots[other] >> col) & 1:
                    pivots[other] ^= row
            pivots[col] = row
    basis = []
    for free_col in (c for c in range(num_vars) if c not in pivots):
        vector = 1 << free_col
        for col, pivot_row in pivots.items():
            if (pivot_row >> free_col) & 1:
                vector |= 1 << col
        basis.append(vector)
    return basis


def f2_rank(rows):
    pivots = {}
    for row in rows:
        while row:
            col = row.bit_length() - 1
            if col in pivots:
                row ^= pivots[col]
            else:
                pivots[col] = row
                break
    return len(pivots)


def frobenius_powers(field, x, count):
    powers = [x]
    for _ in range(count - 1):
        powers.append(field.mul(powers[-1], powers[-1]))
    return powers


def truncated_map_rank(field, deltas, tag_bits):
    n, k = field.n, len(deltas)
    low_mask = (1 << tag_bits) - 1
    columns = []
    for c in range(n):
        powers = frobenius_powers(field, 1 << c, k)
        image = 0
        for j in range(k):
            image ^= field.mul(deltas[j], powers[j])
        columns.append(image & low_mask)
    rows = [sum(((columns[c] >> i) & 1) << c for c in range(n)) for i in range(tag_bits)]
    return f2_rank(rows)


def frobenius_attack_deltas(field, k, tag_bits, rng):
    n = field.n
    forced_bits = min(k - 1, tag_bits)
    if forced_bits == 0:
        return [rng.getrandbits(n) or 1 for _ in range(k)], 0
    rows = []
    for bit in range(forced_bits):
        for c in range(n):
            powers = frobenius_powers(field, 1 << c, k)
            row = 0
            for j in range(k):
                for b in range(n):
                    if (field.mul(1 << b, powers[j]) >> bit) & 1:
                        row |= 1 << (j * n + b)
            rows.append(row)
    basis = f2_nullspace(rows, k * n)
    while True:
        combined = 0
        for vector in basis:
            if rng.getrandbits(1):
                combined ^= vector
        if combined:
            break
    block_mask = (1 << n) - 1
    return [(combined >> (j * n)) & block_mask for j in range(k)], len(basis)


def tag_difference_gf2n(vec_field, keys, deltas):
    acc, key_power = np.zeros_like(keys), keys.copy()
    for delta in deltas:
        acc = acc ^ vec_field.mul(np.full_like(keys, delta), key_power)
        key_power = vec_field.mul(key_power, key_power)
    return acc


def tag_difference_gfp(keys, deltas, p):
    acc, key_power = np.zeros(len(keys), dtype=np.int64), keys.copy()
    for j, delta in enumerate(deltas):
        if j:
            key_power = key_power * key_power % p
        acc = (acc + (delta % p) * key_power) % p
    return acc


def exact_success_gfp(deltas, tag_bits, p=PRIME):
    diff = tag_difference_gfp(np.arange(p, dtype=np.int64), deltas, p)
    low_mask = (1 << tag_bits) - 1
    success = np.where((diff & low_mask) == 0, (p - diff) / p, 0.0)
    success = success + np.where((diff & low_mask) == (p & low_mask), diff / p, 0.0)
    success = np.where(diff == 0, 1.0, success)
    return float(success.mean())


def simulate_success_gfp(deltas, tag_bits, rng, p=PRIME, samples=MC_SAMPLES):
    keys, tags = rng.integers(0, p, samples), rng.integers(0, p, samples)
    diff = tag_difference_gfp(keys, deltas, p)
    low_mask = (1 << tag_bits) - 1
    return float(np.mean((tags & low_mask) == ((tags + diff) % p & low_mask)))


def random_deltas_gfp(k, rng):
    return [rng.randrange(1, PRIME) for _ in range(k)]


def run_gf2_16(rng, np_rng):
    field, vec_field = GF2n(16), GF2nVec(16)
    results = {}
    for tag_bits in TAG_BITS:
        low_mask = (1 << tag_bits) - 1
        for k in MODIFIED_BLOCKS:
            length = 1 << (k - 1)
            deltas, nullity = frobenius_attack_deltas(field, k, tag_bits, rng)
            forced_bits = min(k - 1, tag_bits)
            assert k == 1 or (nullity == (k - forced_bits) * 16
                              and (forced_bits < k - 1 or deltas[-1] != 0))
            rank = truncated_map_rank(field, deltas, tag_bits)
            keys = np_rng.integers(0, field.size, MC_SAMPLES)
            frobenius_mc = float(np.mean((tag_difference_gf2n(vec_field, keys, deltas) & low_mask) == 0))
            random_rate = np.mean([
                2.0 ** -truncated_map_rank(field, [rng.getrandbits(16) or 1 for _ in range(k)], tag_bits)
                for _ in range(RANDOM_DELTA_SAMPLES)])
            gfp_random = np.mean([exact_success_gfp(random_deltas_gfp(k, rng), tag_bits)
                                  for _ in range(RANDOM_DELTA_SAMPLES)])
            gfp_transfer = exact_success_gfp(deltas, tag_bits)
            gfp_best = max(exact_success_gfp(random_deltas_gfp(k, rng), tag_bits)
                           for _ in range(BEST_OF_CANDIDATES))
            gfp_transfer_mc = simulate_success_gfp(deltas, tag_bits, np_rng)
            cell = dict(t=tag_bits, k=k, ell=length, bound=min(1.0, length * 2.0 ** -tag_bits),
                        rank=rank, fer_exact=2.0 ** -rank, fer_mc=frobenius_mc, rand=float(random_rate),
                        gp_rand=float(gfp_random), gp_xfer=gfp_transfer, gp_best=gfp_best,
                        gp_xfer_mc=gfp_transfer_mc, nullity=nullity)
            results[f"{tag_bits},{k}"] = cell
            print(tag_bits, k, cell, flush=True)
    return results


def run_gf2_32(rng):
    field = GF2n(32)
    results = {}
    for tag_bits in (4, 6, 8):
        low_mask = (1 << tag_bits) - 1
        samples = 100_000 if tag_bits < 8 else 400_000
        for k in MODIFIED_BLOCKS:
            deltas, _ = frobenius_attack_deltas(field, k, tag_bits, rng)
            rank = truncated_map_rank(field, deltas, tag_bits)
            random_rate = np.mean([
                2.0 ** -truncated_map_rank(field, [rng.getrandbits(32) or 1 for _ in range(k)], tag_bits)
                for _ in range(10)])
            hits = 0
            for _ in range(samples):
                key_power, diff = rng.getrandbits(32), 0
                for delta in deltas:
                    diff ^= field.mul(delta, key_power)
                    key_power = field.mul(key_power, key_power)
                hits += (diff & low_mask) == 0
            cell = dict(t=tag_bits, k=k, bound=min(1.0, 2.0 ** (k - 1 - tag_bits)), rank=rank,
                        fer_exact=2.0 ** -rank, fer_mc=hits / samples, rand=float(random_rate))
            results[f"{tag_bits},{k}"] = cell
            print("n32", tag_bits, k, cell, flush=True)
    return results


def main():
    rng, np_rng = random.Random(3), np.random.default_rng(3)
    results = {"n16": run_gf2_16(rng, np_rng), "n32": run_gf2_32(rng)}
    with open("../outputs/exp3.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
