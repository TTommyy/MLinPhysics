def sanitize_color(color, fallback=(128, 128, 128)) -> tuple[int, int, int]:
    """Clamp a color-like value to an RGB tuple of ints in 0..255."""
    try:
        vals = [float(c) for c in list(color)[:3]]
        if len(vals) < 3:
            raise ValueError
        return tuple(int(round(min(255.0, max(0.0, v)))) for v in vals)
    except (TypeError, ValueError):
        return tuple(fallback)
