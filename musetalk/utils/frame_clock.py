"""One validated constant-rate clock for extraction, audio indexing and export."""
from fractions import Fraction

_COMMON = (Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001))


def frame_rate(value):
    try:
        rate = Fraction(str(value)).limit_denominator(100000)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Invalid FPS: {value!r}") from exc
    if not 0 < rate <= 120:
        raise ValueError(f"FPS must be greater than 0 and at most 120: {value!r}")
    # Some frontends return 23.976 rather than the precise timebase.
    for standard in _COMMON:
        if abs(rate - standard) < Fraction(1, 1000000):
            return standard
    return rate


def frame_count(samples, sample_rate, fps):
    return (samples * frame_rate(fps)) // sample_rate


def feature_index(frame_number, feature_rate, fps):
    return (frame_number * feature_rate) // frame_rate(fps)
