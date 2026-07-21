class ContiguousAllocator:
    def __init__(self, capacity_bytes: int):
        self.capacity_bytes = capacity_bytes
        self.free_spans = [(0, capacity_bytes)]
        self.allocs = {}  # obj_id -> (start, size, kind)

    def allocate(self, obj_id: str, size_bytes: int, kind: str) -> bool:
        for i, (start, size) in enumerate(self.free_spans):
            if size >= size_bytes:
                self.allocs[obj_id] = (start, size_bytes, kind)
                if size == size_bytes:
                    self.free_spans.pop(i)
                else:
                    self.free_spans[i] = (start + size_bytes, size - size_bytes)
                return True
        return False

    def free(self, obj_id: str):
        if obj_id not in self.allocs:
            return
        start, size, _ = self.allocs.pop(obj_id)
        self.free_spans.append((start, size))
        self._merge()

    def _merge(self):
        self.free_spans.sort()
        merged = []
        for s, sz in self.free_spans:
            if not merged:
                merged.append((s, sz))
            else:
                ps, psz = merged[-1]
                if ps + psz == s:
                    merged[-1] = (ps, psz + sz)
                else:
                    merged.append((s, sz))
        self.free_spans = merged

    def live_bytes(self):
        return sum(sz for _, sz, _ in self.allocs.values())

    def live_bytes_by_kind(self, kind: str):
        return sum(sz for _, sz, k in self.allocs.values() if k == kind)

    def free_bytes(self):
        return sum(sz for _, sz in self.free_spans)

    def largest_free_span(self):
        return max((sz for _, sz in self.free_spans), default=0)

    def external_fragmentation(self):
        free_b = self.free_bytes()
        if free_b <= 0:
            return 0.0
        return 1.0 - (self.largest_free_span() / free_b)

    def compact(self):
        """
        Pack all live allocations to the front. Return bytes moved.
        """
        items = sorted(self.allocs.items(), key=lambda kv: kv[1][0])
        new_allocs = {}
        cursor = 0
        moved = 0

        for obj_id, (old_start, sz, kind) in items:
            if old_start != cursor:
                moved += sz
            new_allocs[obj_id] = (cursor, sz, kind)
            cursor += sz

        self.allocs = new_allocs
        self.free_spans = []
        if cursor < self.capacity_bytes:
            self.free_spans.append((cursor, self.capacity_bytes - cursor))
        return moved
