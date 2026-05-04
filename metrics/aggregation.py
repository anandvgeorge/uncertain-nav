def aggregate_per_frame(frames, fn):
    return [
        {"t": f.step, "value": fn(f)}
        for f in frames
    ]


def aggregate_pairwise(frames, fn):
    return [
        {
            "t0": frames[i].step,
            "t1": frames[i+1].step,
            "value": fn(frames[i], frames[i+1])
        }
        for i in range(len(frames)-1)
    ]
