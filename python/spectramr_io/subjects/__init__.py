"""torchio's container, transform and patch-sampling API on the compiled core.

Every name is also reachable as ``spectramr_io.<name>``, so torchio code ports by writing ``sio``
for ``tio``. ``Image``/``Subject`` are dicts of torch tensors; the stock transforms move voxels in
Rust with the GIL released. Random operations draw from named Philox streams: inside a loader, in
a :func:`draw_scope`, or after :func:`seed`; otherwise they raise. The draws are not torchio's.
"""

from types import SimpleNamespace

from spectramr_io.hooks import seed
from spectramr_io.subjects.affine import Affine, RandomAffine
from spectramr_io.subjects.artifacts import (
    Ghosting,
    RandomGhosting,
    RandomSpike,
    Spike,
)
from spectramr_io.subjects.compose import Compose, OneOf
from spectramr_io.subjects.constants import DATA, LOCATION
from spectramr_io.subjects.crop_or_pad import CropOrPad
from spectramr_io.subjects.degrade import Degrade, degradations
from spectramr_io.subjects.draws import draw_scope
from spectramr_io.subjects.elastic import ElasticDeformation, RandomElasticDeformation
from spectramr_io.subjects.filters import Blur, RandomBlur, RescaleIntensity
from spectramr_io.subjects.grid import GridAggregator, GridSampler
from spectramr_io.subjects.image import Image, LabelMap, ScalarImage
from spectramr_io.subjects.intensity import (
    BiasField,
    Gamma,
    Noise,
    RandomBiasField,
    RandomGamma,
    RandomNoise,
    ZNormalization,
)
from spectramr_io.subjects.loader import SubjectsDataset, SubjectsLoader
from spectramr_io.subjects.misc import Lambda
from spectramr_io.subjects.queue import Queue
from spectramr_io.subjects.resample import RandomAnisotropy, Resample, Resize
from spectramr_io.subjects.samplers import PatchSampler, UniformSampler
from spectramr_io.subjects.spatial import Crop, Flip, Pad, RandomFlip
from spectramr_io.subjects.subject import Subject
from spectramr_io.subjects.transform import (  # noqa: F401  (RandomTransform is in transforms)
    IntensityTransform,
    RandomTransform,
    SpatialTransform,
    Transform,
)
from spectramr_io.subjects.weighted_samplers import LabelSampler, WeightedSampler

_TRANSFORM_NAMES = [
    "Affine",
    "Compose",
    "Crop",
    "CropOrPad",
    "ElasticDeformation",
    "Flip",
    "IntensityTransform",
    "Lambda",
    "OneOf",
    "Pad",
    "RandomAffine",
    "RandomAnisotropy",
    "RandomBiasField",
    "RandomBlur",
    "RandomElasticDeformation",
    "RandomFlip",
    "RandomGamma",
    "RandomGhosting",
    "RandomNoise",
    "RandomSpike",
    "RandomTransform",
    "Resample",
    "RescaleIntensity",
    "Resize",
    "SpatialTransform",
    "Transform",
    "ZNormalization",
    "BiasField",
    "Blur",
    "Gamma",
    "Ghosting",
    "Noise",
    "Spike",
    "Degrade",
]
_DATA_NAMES = [
    "GridAggregator",
    "GridSampler",
    "LabelSampler",
    "PatchSampler",
    "Queue",
    "SubjectsDataset",
    "SubjectsLoader",
    "UniformSampler",
    "WeightedSampler",
]
transforms = SimpleNamespace(**{name: globals()[name] for name in _TRANSFORM_NAMES})
data = SimpleNamespace(**{name: globals()[name] for name in _DATA_NAMES})

__all__ = [
    "DATA",
    "LOCATION",
    "Affine",
    "BiasField",
    "Blur",
    "Compose",
    "Crop",
    "CropOrPad",
    "Degrade",
    "ElasticDeformation",
    "Flip",
    "Gamma",
    "Ghosting",
    "GridAggregator",
    "GridSampler",
    "Image",
    "IntensityTransform",
    "LabelMap",
    "LabelSampler",
    "Lambda",
    "Noise",
    "OneOf",
    "Pad",
    "PatchSampler",
    "Queue",
    "RandomAffine",
    "RandomAnisotropy",
    "RandomBiasField",
    "RandomBlur",
    "RandomElasticDeformation",
    "RandomFlip",
    "RandomGamma",
    "RandomGhosting",
    "RandomNoise",
    "RandomSpike",
    "Resample",
    "RescaleIntensity",
    "Resize",
    "ScalarImage",
    "SpatialTransform",
    "Spike",
    "Subject",
    "SubjectsDataset",
    "SubjectsLoader",
    "Transform",
    "UniformSampler",
    "WeightedSampler",
    "ZNormalization",
    "data",
    "degradations",
    "draw_scope",
    "seed",
    "transforms",
]
