import numpy


def cosine_similarity(vec1, vec2):
    """Compute the cosine similarity between two vectors."""

    vec1 = numpy.asarray(vec1, dtype=float)
    vec2 = numpy.asarray(vec2, dtype=float)

    if vec1.ndim != 1 or vec2.ndim != 1:
        raise ValueError("Input vectors must be one-dimensional.")
    if vec1.shape != vec2.shape:
        raise ValueError("Input vectors must have the same shape.")
    if not numpy.isfinite(vec1).all() or not numpy.isfinite(vec2).all():
        raise ValueError("Input vectors must not contain NaN or infinite values.")

    norm1 = numpy.linalg.norm(vec1)
    norm2 = numpy.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0

    return float(numpy.dot(vec1, vec2) / (norm1 * norm2))

