"""A judge outage stalls the reward (retried until the judge answers, every failure logged), never
scores it by default."""
from types import SimpleNamespace

from closedbook.train import reward


class Flaky:
    def __init__(self, failures):
        self.failures, self.calls = failures, 0

    def chat(self, messages, sample=0, **kw):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("server unavailable")
        return {"content": '{"correct": true}'}


def test_outage_is_retried_and_logged(tmp_path, monkeypatch):
    log = tmp_path / "reward_errors.log"
    monkeypatch.setenv("DA_REWARD_LOG", str(log))
    monkeypatch.setattr(reward.time, "sleep", lambda s: None)
    monkeypatch.setattr(reward, "ALARM_AFTER", 0.0)
    ex = SimpleNamespace(source="train/x", id="1", question="Q")
    b = Flaky(failures=3)
    v, retries = reward.judged(b, ex, "<answer>A</answer>", "rubric")
    assert v["correct"] is True and retries == 3 and b.calls == 4
    lines = log.read_text().splitlines()
    assert sum("judge error" in x for x in lines) == 3
    assert sum(x.split(" ", 4)[4].startswith("ALARM") for x in lines) == 1
