import random
from collections import defaultdict


def stratified_ids(types, total, count, seed):
    if not 0 < count <= total:
        raise ValueError(f"Requested {count} samples from {total}")
    groups = defaultdict(list)
    for i in range(total):
        groups[types[i]].append(i)
    quotas = {t: count * len(group) // total for t, group in groups.items()}
    remainder_order = sorted(
        quotas, key=lambda t: (-(count * len(groups[t]) % total), t)
    )
    for t in remainder_order[: count - sum(quotas.values())]:
        quotas[t] += 1
    rng = random.Random(seed)
    return sorted(
        i for t, group in sorted(groups.items()) for i in rng.sample(group, quotas[t])
    )
