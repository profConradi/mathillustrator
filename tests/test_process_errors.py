import numpy as np
import pytest

import mathillustrator as mi


def test_an_error_in_a_process_is_reported_every_time():
    def process(rng):
        state = np.zeros((8, 8), int)
        while True:
            yield state
            raise ValueError("wrong step")

    obj = mi.sample(process, steps=5)
    for _ in range(3):
        with pytest.raises(ValueError, match="wrong step"):
            obj.render(size=(48, 48))
    assert (obj.at(steps=1).state() == 0).all()
