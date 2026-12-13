"""Window ordering for the paired 25M-token FineWeb experiments."""
import numpy as np
import torch


class Mix25:
    def __init__(self, general, edu, mode, seed):
        steps, batch, context = 1526, 32, 512
        self.pools = (general, edu)
        total = steps * batch
        edu_total = total // 4
        boundary = round(0.8 * steps)
        early = round(boundary * batch * 0.2)
        # Round cumulative counts so every batch stays close to its target share.
        if mode == "constant":
            cumulative = np.arange(steps + 1) * (batch // 4)
        elif mode == "late":
            cumulative = np.rint(np.interp(np.arange(steps + 1),
                                 [0, boundary, steps], [0, early, edu_total])).astype(int)
        else:
            raise ValueError(f"Unknown mix mode: {mode}")
        self.edu_counts = cumulative
        # Both schedules draw the same two lists of windows in the same source order.
        self.starts = [
            torch.randint(len(pool) - context, (count,),
                          generator=torch.Generator().manual_seed(seed + i)).tolist()
            for i, (pool, count) in enumerate(zip(self.pools, (total - edu_total, edu_total)))
        ]

    def batch(self, step, device, make_targets):
        lo, hi = self.edu_counts[step:step + 2]
        ranges = ((32 * step - lo, 32 * (step + 1) - hi), (lo, hi))
        windows = [pool[start:start + 513]
                   for pool, starts, (a, b) in zip(self.pools, self.starts, ranges)
                   for start in starts[a:b]]
        return make_targets(torch.from_numpy(np.stack(windows).astype(np.int64)).to(device))
