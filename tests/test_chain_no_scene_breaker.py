import pytest

from georisk.aoi import BBox
from georisk.config import Settings
from georisk.providers.base import NoSceneFound
from georisk.providers.chain import AllProvidersFailed, ProviderChain
from georisk.resilience import CircuitBreaker


class _Cloudy:
    name = "a"

    def probe(self): ...

    def load(self, bbox, *, days, max_cloud, grid):
        raise NoSceneFound("cloudy here")


def test_no_scene_found_does_not_trip_provider_circuit_breaker():
    c = ProviderChain([_Cloudy()], Settings(retry_attempts=1), sleep=lambda s: None)
    for _ in range(2):  # two cloudy locations; the provider itself is healthy
        with pytest.raises(AllProvidersFailed):
            c.load(BBox(0, 0, 0.01, 0.01))
    assert c.breakers["a"].state == "closed"


def test_breaker_healthy_exception_resets_failures_but_other_errors_still_count():
    def boom():
        raise RuntimeError("down")

    def cloudy():
        raise NoSceneFound("cloudy")

    b = CircuitBreaker(failure_threshold=2, healthy=(NoSceneFound,))
    with pytest.raises(RuntimeError):
        b.call(boom)
    with pytest.raises(NoSceneFound):
        b.call(cloudy)  # provider answered: the earlier failure no longer counts
    with pytest.raises(RuntimeError):
        b.call(boom)
    assert b.state == "closed"
    with pytest.raises(RuntimeError):
        b.call(boom)
    assert b.state == "open"
