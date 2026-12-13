"""MLX cache experiment with geometrically growing storage per execution slot."""

import mlx.core as mx

from basil_mlx import MLXEngine


class ChunkedEngine(MLXEngine):
    """Append clean blocks through slice updates and retain capacity across resets."""

    def reset_cache(self):
        if not hasattr(self, "cache"):
            self.cache = [None] * len(self.schedule)
        self.cache_len = 0

    def extend_cache(self, x0, target_len):
        if target_len <= self.cache_len:
            return 0
        if (
            target_len % self.B_sz
            or target_len > self.max_seq
            or x0.ndim != 2
            or x0.shape[0] != 1
            or target_len > x0.shape[1]
        ):
            raise ValueError("cache extension needs complete clean blocks within the context limit")
        return super().extend_cache(x0, target_len)

    def attend(self, slot, q, k, v, write):
        start = self.cache_len
        if write:
            end = start + k.shape[2]
            stored = self.cache[slot]
            capacity = 0 if stored is None else stored[0].shape[2]
            if end > capacity:
                new_capacity = min(self.max_seq, max(end, 2 * capacity))
                if start:
                    # Copy the live prefix only when this slot grows.
                    stored = tuple(
                        mx.pad(a[:, :, :start], [(0, 0), (0, 0), (0, new_capacity - start), (0, 0)])
                        for a in stored
                    )
                else:
                    shape = (1, k.shape[1], new_capacity, k.shape[3])
                    stored = (mx.zeros(shape, dtype=k.dtype), mx.zeros(shape, dtype=v.dtype))
                self.cache[slot] = stored
            # MLX can donate the backing buffer to the new array when the old
            # value has no other users. Do not keep a view across extensions.
            stored[0][:, :, start:end] = k
            stored[1][:, :, start:end] = v
            k, v = (a[:, :, :end] for a in stored)
        elif start:
            pk, pv = (a[:, :, :start] for a in self.cache[slot])
            shape = (q.shape[0], *pk.shape[1:])
            k = mx.concatenate([mx.broadcast_to(pk, shape), k], axis=2)
            v = mx.concatenate([mx.broadcast_to(pv, shape), v], axis=2)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
