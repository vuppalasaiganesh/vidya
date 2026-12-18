"""Request-local prompt lookup for greedy packed decoding."""


class Lookup:
    def __init__(self, prompt, maximum):
        self.maximum = maximum
        self.width = min(3, maximum)
        self.tokens = list(prompt[-8192:])
        self.positions = {}
        self.cooldown = 0
        self.proposed = self.accepted = self.batches = 0
        for end in range(3, len(self.tokens)+1):
            self.positions[tuple(self.tokens[end-3:end])] = end

    def append(self, token, room):
        self.tokens.append(token)
        key = tuple(self.tokens[-3:])
        end = self.positions.get(key)
        self.positions[key] = len(self.tokens)
        if len(self.tokens) >= 16384:
            self.tokens = self.tokens[-8192:]
            self.positions = {tuple(self.tokens[j-3:j]): j for j in range(3,8193)}
            return []
        if self.cooldown:
            self.cooldown -= 1
            return []
        if end is None or room < 1:
            return []
        return self.tokens[end:min(end+min(self.width, room), len(self.tokens)-1)]

    def verify(self, draft, predictions):
        """Accept only until first mismatch, then emit the target's next token."""
        if len(predictions) != len(draft)+1:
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
            self.width = max(1, self.width//2)
            self.cooldown = 8
        elif used == len(draft):
            self.width = min(self.maximum, self.width+1)
        else:
            self.width = used
        return predictions[:used+1]
