"""Optional device projection and snapshot inference. Imported only on demand."""

import torch


class TensorBackend:
    # Bound the largest temporary matrices, including for 1M KCs. Use smaller
    # limits in unit tests to exercise the same chunking on a CPU-only host.
    max_elements = 4_000_000

    def __init__(self, body, device):
        self.device = torch.device(device)
        self.table = torch.as_tensor(body.wiring.T.copy().astype("int64"), device=self.device)
        self.n = self.table.shape[1]
        self.ids = torch.arange(self.n, device=self.device)
        self.ranks = torch.arange(body.top_k, device=self.device)
        self.revision = None
        self.refresh(body)

    def refresh(self, body):
        revision = body._model.revision
        if revision != self.revision:
            # Effective weights include consolidation, hidden groups and decay.
            # A delayed ForwardState.learn() can invalidate this mirror too.
            values = body.weights
            if body.learning_rule == "count":
                values = values.astype("float64")
            self.weights = torch.as_tensor(values, device=self.device)
            self.revision = revision

    @property
    def storage_bytes(self):
        return sum(t.numel()*t.element_size() for t in
                   (self.table, self.ids, self.ranks, self.weights))

    def chunks(self, body, rows):
        size = max(1, self.max_elements // max(self.n, body.top_k * body.output_dim))
        for start in range(0, len(rows), size):
            x = torch.as_tensor(rows[start:start+size], device=self.device, dtype=torch.float64)
            if not torch.isfinite(x).all():
                raise ValueError("expected finite features")
            # Preserve native fan-in order, including repeated input indices.
            scores = x.index_select(1, self.table[0])
            for column in self.table[1:].unbind():
                scores.add_(x.index_select(1, column))
            if not torch.isfinite(scores).all():
                raise OverflowError("non-finite KC sum")
            # topk alone breaks ties arbitrarily. Use it only for the cutoff.
            # Keep all higher scores, then take the lowest tied ids. A stable
            # sort of just K entries restores the exact native ranking.
            cut = scores.topk(body.top_k, sorted=False).values.amin(1, keepdim=True)
            keys = torch.where(scores > cut, self.ids,
                               torch.where(scores == cut, self.ids + self.n, 2*self.n))
            winners = keys.topk(body.top_k, largest=False, sorted=True).indices
            order = scores.gather(1, winners).argsort(dim=1, descending=True, stable=True)
            yield winners.gather(1, order)

    def candidates(self, body, rows):
        for ids in self.chunks(body, rows):
            yield from ids.cpu().numpy().astype("uint32")

    def _read(self, body, ids):
        values = self.weights[:, ids].transpose(0, 1).double()
        binary = body.learning_rule == "binary"
        decay = body.learning_rule == "decay"
        k = body.top_k
        if body.adaptive_k and body.min_k < k:
            hits = 1 - values if binary else values.clamp_max(1)
            if decay:
                # A different summation order at a half-integer can change K.
                sums = hits[:, :, 0].clone()
                for part in hits[:, :, 1:].unbind(2):
                    sums.add_(part)
            else:
                sums = hits.sum(2)
            scaled = (k-body.min_k)*sums.amax(1, keepdim=True)/k
            base = scaled.floor()
            k = k - (base + ((scaled-base) >= .5))
            values = values.masked_fill((self.ranks >= k).unsqueeze(1), 0)
        evidence = values.sum(2) / k
        if binary:
            return 1 - evidence
        total = evidence.sum(1, keepdim=True)
        return evidence / torch.where(total > 0, total, 1.)

    @torch.no_grad()
    def predict(self, body, rows):
        self.refresh(body)
        if not len(rows):
            return torch.empty((0, body.output_dim), device=self.device, dtype=torch.float64)
        return torch.cat([self._read(body, ids) for ids in self.chunks(body, rows)])
