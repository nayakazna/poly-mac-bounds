import json
import random
import time
from collections import Counter

from gf import GF2n, GFp, poly_gcd, poly_hash, poly_trim

P130 = 2 ** 130 - 5
FIELDS = [GF2n(8), GFp(251), GF2n(16), GFp(65521), GF2n(128), GFp(P130, "GF(2^130-5)")]
RECOVERY_LENGTH = 8
RECOVERY_TRIALS = {256: 3000, 251: 3000, 65536: 500, 65521: 500, 2 ** 128: 100, P130: 100}
TIMING_LENGTHS = [4, 8, 16, 32, 64, 128]
TIMING_TRIALS = 15
ROOT_COUNT_TRIALS = 2000


def difference_poly(field, base_msg, other_msg, base_tag, other_tag):
    return [field.sub(base_tag, other_tag)] + [field.sub(a, b) for a, b in zip(other_msg, base_msg)]


def recover_key(field, rng, length, max_queries=12):
    key, mask = field.rand(rng), field.rand(rng)
    messages = [[field.rand(rng) for _ in range(length)] for _ in range(max_queries)]
    tags = [field.add(poly_hash(field, key, m), mask) for m in messages]

    start = time.perf_counter()
    gcd = None
    for i in range(1, max_queries):
        diff = difference_poly(field, messages[0], messages[i], tags[0], tags[i])
        gcd = diff if gcd is None else poly_gcd(field, gcd, diff)
        poly_trim(field, gcd)
        if i >= 2 and len(gcd) == 2:
            break
    elapsed = time.perf_counter() - start

    queries_used = i + 1
    key_recovered = False
    forgery_accepted = False
    if len(gcd) == 2:
        guessed_key = field.mul(field.neg(gcd[0]), field.inv(gcd[1]))
        key_recovered = guessed_key == key
    if key_recovered:
        guessed_mask = field.sub(tags[0], poly_hash(field, guessed_key, messages[0]))
        target = [field.rand(rng) for _ in range(length)]
        forged_tag = field.add(poly_hash(field, guessed_key, target), guessed_mask)
        forgery_accepted = forged_tag == field.add(poly_hash(field, key, target), mask)
    return queries_used, key_recovered, forgery_accepted, elapsed


def count_key_candidates(field, rng, length):
    msg_a = [field.rand(rng) for _ in range(length)]
    msg_b = [field.rand(rng) for _ in range(length)]
    key, mask = field.rand(rng), field.rand(rng)
    tag_a = field.add(poly_hash(field, key, msg_a), mask)
    tag_b = field.add(poly_hash(field, key, msg_b), mask)
    diff = difference_poly(field, msg_a, msg_b, tag_a, tag_b)
    candidates = 0
    for x in range(field.size):
        acc = field.zero
        for c in reversed(diff):
            acc = field.add(field.mul(acc, x), c)
        candidates += acc == field.zero
    return candidates


def main():
    rng = random.Random(7)
    results = {"dist": {}, "time": {}, "roots": {}}

    for field in FIELDS:
        trials = RECOVERY_TRIALS[field.size]
        queries_hist, keys_recovered, forgeries = Counter(), 0, 0
        for _ in range(trials):
            queries, recovered, forged, _ = recover_key(field, rng, RECOVERY_LENGTH)
            queries_hist[queries] += 1
            keys_recovered += recovered
            forgeries += forged
        results["dist"][field.name] = dict(
            trials=trials,
            used={str(q): n for q, n in sorted(queries_hist.items())},
            key_ok=keys_recovered,
            forgery_ok=forgeries,
            mean_msgs=sum(q * n for q, n in queries_hist.items()) / trials,
        )
        print(field.name, results["dist"][field.name], flush=True)

    for field in (GF2n(8), GFp(251)):
        counts = [count_key_candidates(field, rng, RECOVERY_LENGTH) for _ in range(ROOT_COUNT_TRIALS)]
        results["roots"][field.name] = dict(
            mean=sum(counts) / len(counts),
            max=max(counts),
            hist={str(c): n for c, n in sorted(Counter(counts).items())},
        )
        print(field.name, results["roots"][field.name], flush=True)

    for field in FIELDS[2:]:
        results["time"][field.name] = {}
        for length in TIMING_LENGTHS:
            durations = []
            for _ in range(TIMING_TRIALS):
                _, recovered, forged, elapsed = recover_key(field, rng, length)
                assert recovered and forged
                durations.append(elapsed)
            mean_ms = 1000 * sum(durations) / len(durations)
            results["time"][field.name][str(length)] = mean_ms
            print(field.name, length, mean_ms, "ms", flush=True)

    with open("../outputs/exp2.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
