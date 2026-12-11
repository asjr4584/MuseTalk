"""Model-independent output-to-source frame indexing for MuseTalk."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Slot:
    output_index: int
    source_index: int
    cycle_index: int


def source_box(frame, bbox, extra_margin=0):
    """Return a valid in-frame box, or None; never pass a miss to a model."""
    if frame is None:
        raise ValueError("Source frame failed to decode")
    height, width = frame.shape[:2]
    if bbox is None or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = map(int, bbox)
    except (ValueError, OverflowError, TypeError):
        return None
    if x1 >= x2 or y1 >= y2:
        return None
    box = max(x1, 0), max(y1, 0), min(x2, width), min(y2 + extra_margin, height)
    return box if box[0] < box[2] and box[1] < box[3] else None


def iter_indexed_results(audio_chunks, cycle_latents, batch_size, infer):
    """Yield (slot, prediction), including a None prediction for each miss."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    n_audio_frames = len(audio_chunks)
    if n_audio_frames == 0:
        raise ValueError("Audio does not produce any video frames")
    if not cycle_latents or len(cycle_latents) % 2:
        raise ValueError("Expected a nonempty forward/reverse latent cycle")

    source_count = len(cycle_latents) // 2
    cycle_size = len(cycle_latents)
    for start in range(0, n_audio_frames, batch_size):
        slots = []
        valid = []
        for output_index in range(start, min(start + batch_size, n_audio_frames)):
            cycle_index = output_index % cycle_size
            source_index = (cycle_index if cycle_index < source_count
                            else cycle_size - cycle_index - 1)
            slot = Slot(output_index, source_index, cycle_index)
            slots.append(slot)
            latent = cycle_latents[cycle_index]
            if latent is not None:
                valid.append((slot, audio_chunks[output_index], latent))
        predictions = {}
        if valid:
            decoded = list(infer([x[1] for x in valid], [x[2] for x in valid]))
            if len(decoded) != len(valid):
                raise RuntimeError("Inference returned the wrong number of frames")
            for (slot, _, _), prediction in zip(valid, decoded):
                if prediction is None:
                    raise RuntimeError("Inference returned an empty frame")
                predictions[slot.output_index] = prediction
        for slot in slots:
            yield slot, predictions.get(slot.output_index)
