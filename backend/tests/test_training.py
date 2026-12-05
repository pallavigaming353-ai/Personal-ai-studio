import pytest

pytest.importorskip("torch")
from scripts.train_astra_native import accumulation_window


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (102, (102, 4)),
        (103, (102, 4)),
        (105, (102, 4)),
        (106, (106, 4)),
        (109, (106, 4)),
        (110, (110, 1)),
    ],
)
def test_resumed_accumulation_windows_align_to_resume_step(step, expected):
    # A resumed checkpoint can end at a step that is not divisible by 4.
    assert accumulation_window(step, start_step=101, final_step=110, accumulation=4) == expected


def test_accumulation_window_handles_partial_final_group():
    assert accumulation_window(105, start_step=100, final_step=106, accumulation=4) == (105, 2)
    assert accumulation_window(106, start_step=100, final_step=106, accumulation=4) == (105, 2)


def test_accumulation_window_rejects_invalid_step_and_factor():
    with pytest.raises(ValueError):
        accumulation_window(101, start_step=101, final_step=110, accumulation=4)
    with pytest.raises(ValueError):
        accumulation_window(102, start_step=101, final_step=110, accumulation=0)
