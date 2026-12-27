"""Plain stand-ins for the image and subject classes a dataset index builds, so its items are
tested without the training package."""

import spectramr_io as sio

PRECISION = [("precision", "header"), ("compute", None)]


class Image(sio.ImageCore):
    """The compiled image class, with no training-side methods."""


class Subject(sio.SubjectCore):
    """The compiled subject class, with no training-side methods."""


def index(kind, entries, options=()):
    """A `DatasetIndex` of `(path, slice, links, derived)` entries."""
    rows = [(str(p), k, "g", [(r, str(q)) for r, q in links], [], derived)
            for p, k, links, derived in entries]  # fmt: skip
    return sio.DatasetIndex(kind, rows, [*options, *PRECISION])


def item(kind, path, k=None, links=(), derived=(), options=()):
    return index(kind, [(path, k, links, list(derived))], options).get(0, Image, Subject, None)
