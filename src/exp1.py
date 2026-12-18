import json
import random

import numpy as np

from gf import GF2nVec, GFpVec, poly_hash_vec, poly_mul_linear

FIELDS = [("GF(2^8)", GF2nVec(8)), ("GF(2^12)", GF2nVec(12)),
          ("GF(251)", GFpVec(251)), ("GF(4093)", GFpVec(4093))]
MESSAGE_LENGTHS = [1, 2, 4, 8, 16, 32]
MC_SAMPLES = 400_000
RANDOM_POLY_SAMPLES = 300


def count_roots(vec_field, coeffs):
    points = np.arange(vec_field.size, dtype=np.int64)
    acc = np.zeros_like(points)
    for c in reversed(coeffs):
        acc = vec_field.add(vec_field.mul(acc, points), np.full_like(points, c))
    return int(np.count_nonzero(acc == 0))


def forgery_from_poly(field, coeffs, length):
    coeffs = coeffs + [field.zero] * (length + 1 - len(coeffs))
    return coeffs[1:length + 1], field.neg(coeffs[0])


def simulate_forgery_rate(vec_field, block_deltas, tag_delta, length, rng):
    keys = vec_field.rand(rng, MC_SAMPLES)
    masks = vec_field.rand(rng, MC_SAMPLES)
    message = [vec_field.rand(rng, MC_SAMPLES) for _ in range(length)]
    tag = vec_field.add(poly_hash_vec(vec_field, keys, message), masks)
    forged_message = [vec_field.add(message[i], np.int64(block_deltas[i])) for i in range(length)]
    forged_tag = vec_field.add(tag, np.int64(tag_delta))
    accepted = vec_field.add(poly_hash_vec(vec_field, keys, forged_message), masks) == forged_tag
    return float(np.mean(accepted))


def random_root_rate(vec_field, length, py_rng):
    q = vec_field.size
    total_roots = 0
    for _ in range(RANDOM_POLY_SAMPLES):
        coeffs = [py_rng.randrange(q) for _ in range(length + 1)]
        while not any(coeffs[1:]):
            coeffs = [py_rng.randrange(q) for _ in range(length + 1)]
        total_roots += count_roots(vec_field, coeffs)
    return total_roots / RANDOM_POLY_SAMPLES / q


def main():
    np_rng, py_rng = np.random.default_rng(1), random.Random(1)
    results = {}
    for name, vec_field in FIELDS:
        field, q = vec_field.scalar, vec_field.size
        results[name] = {}
        for length in MESSAGE_LENGTHS:
            worst_poly = [field.one]
            for root in py_rng.sample(range(q), length):
                worst_poly = poly_mul_linear(field, worst_poly, root)
            block_deltas, tag_delta = forgery_from_poly(field, worst_poly, length)
            assert any(block_deltas)
            results[name][length] = dict(
                bound=length / q,
                adv_exact=count_roots(vec_field, worst_poly) / q,
                adv_mc=simulate_forgery_rate(vec_field, block_deltas, tag_delta, length, np_rng),
                rand_exact=random_root_rate(vec_field, length, py_rng),
            )
            print(name, length, results[name][length], flush=True)
    with open("../outputs/exp1.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
