def generate(session, start_at=0, noisy=None):
    """Run the remaining denoising stages and keep their clean predictions."""
    if noisy is None:
        noisy = session.noise(start_at)

    trace = []
    for step in range(start_at, 4):
        clean = session.predict(noisy, step)
        trace.append(clean)
        if step < 3:
            noisy = session.renoise(clean, step + 1)

    return trace[-1], trace
