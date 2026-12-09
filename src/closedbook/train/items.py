"""Training items by reference: (samples tag, source, id) names an Example of
data/samples/<tag>/<source>.jsonl (closedbook.data), the frozen item files rollouts and rewards read."""
import functools

from closedbook.data import read_samples


@functools.lru_cache(maxsize=64)
def _by_id(samples, source):
    return {ex.id: ex for ex in read_samples(samples, source)}


def example(samples, source, item_id):
    return _by_id(samples, source)[item_id]
