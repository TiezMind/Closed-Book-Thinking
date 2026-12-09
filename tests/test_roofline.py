import pytest

from closedbook.roofline import wall_time

# Paper Table 5 (mean decode steps D, mean attended tokens A) and Table 3 totals in ms.
CASES = [
    ("gemma-4-31B-it", 332, 13.43e6, 269.1),
    ("gemma-4-31B-it", 448, 6.45e6, 192.3),
    ("Qwen3.6-27B", 573, 22.54e6, 306.2),
    ("Qwen3.6-27B", 752, 15.52e6, 237.3),
]


@pytest.mark.parametrize("model,steps,attended,total_ms", CASES)
def test_reproduces_table3(model, steps, attended, total_ms):
    assert wall_time(model, steps, attended)["total"] * 1e3 == pytest.approx(total_ms, abs=0.25)
