"""Request-local hierarchical multi-order prompt lookup for greedy packed decoding."""


class Lookup:
    """Hierarchical 4-gram / 3-gram / 2-gram suffix matcher for lossless greedy speculation."""

    def __init__(self, prompt, maximum):
        self.maximum = maximum
        self.width = min(3, maximum)
        self.tokens = list(prompt[-8192:])
        self.tables = {4: {}, 3: {}, 2: {}}
        self.positions = self.tables[3]
        self.cooldown = 0
        self.proposed = self.accepted = self.batches = 0
        self._rebuild()

    def _rebuild(self):
        for n in (4, 3, 2):
            tbl = self.tables[n]
            tbl.clear()
            for end in range(n, len(self.tokens) + 1):
                tbl[tuple(self.tokens[end - n:end])] = end

    def append(self, token, room):
        self.tokens.append(token)
        tlen = len(self.tokens)
        end = None
        if tlen >= 4:
            end = self.tables[4].get(tuple(self.tokens[-4:]))
        if end is None and tlen >= 3:
            end = self.tables[3].get(tuple(self.tokens[-3:]))
        if end is None and tlen >= 2 and self.width >= 2 and not self.cooldown:
            end = self.tables[2].get(tuple(self.tokens[-2:]))

        for n in (4, 3, 2):
            if tlen >= n:
                self.tables[n][tuple(self.tokens[-n:])] = tlen

        if tlen >= 16384:
            self.tokens = self.tokens[-8192:]
            self._rebuild()
            return []
        if self.cooldown:
            self.cooldown -= 1
            return []
        if end is None or room < 1:
            return []
        return self.tokens[end:min(end + min(self.width, room), tlen - 1)]

    def verify(self, draft, predictions):
        """Accept only until first mismatch, then emit the target's next token."""
        if len(predictions) != len(draft) + 1:
            raise ValueError("Expected one target prediction per position and a bonus token")
        used = 0
        for guess, actual in zip(draft, predictions):
            if guess != actual:
                break
            used += 1
        self.proposed += len(draft)
        self.accepted += used
        self.batches += 1
        if not used:
            self.width = max(1, self.width // 2)
            self.cooldown = 8
        elif used == len(draft):
            self.width = min(self.maximum, self.width + 1)
        else:
            self.width = used
        return predictions[:used + 1]
