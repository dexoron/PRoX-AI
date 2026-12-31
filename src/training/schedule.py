import math


class SequenceSchedule:
    """Offsets are global token counts at optimizer boundaries."""

    def __init__(self, spec, world_size):
        self.stages = [tuple(map(int, item.split(":"))) for item in spec.split(",")]
        self.world_size = world_size
        if self.stages[0][0] != 0:
            raise ValueError("first offset must be zero")
        previous = None
        for stage in self.stages:
            offset, length, batch, accum = stage
            if min(length, batch, accum) < 1:
                raise ValueError("sequence length, batch and accumulation must be positive")
            if previous:
                delta = offset - previous[0]
                if delta <= 0 or delta % self.size(previous):
                    raise ValueError("transition must align with the preceding effective batch")
            previous = stage

    def size(self, stage):
        return math.prod(stage[1:]) * self.world_size

    def at(self, tokens):
        return next(stage for stage in reversed(self.stages) if stage[0] <= tokens)

    def steps(self, budget):
        total = 0
        for i, stage in enumerate(self.stages):
            end = self.stages[i + 1][0] if i + 1 < len(self.stages) else budget
            total += math.ceil((min(end, budget) - stage[0]) / self.size(stage))
            if end >= budget:
                break
        return total

    def apply(self, args, data, tokens):
        _, length, args.micro_batch, args.grad_accum = self.at(tokens)
        for _, source, _ in data.parts:
            source.seq_len = length
        return length
