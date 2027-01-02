# Using spectramr_io on its own

spectramr_io is a normal Python package. It does not need
[spectramr](https://github.com/adnaneGdihi/spectramr): you can use it to read and write MRI files,
draw k-space masks, reconstruct images and feed a PyTorch training loop.

The examples run from top to bottom in one Python session. They make their own data.

## Install

```bash
pip install spectramr-io          # readers and writers; needs only NumPy
pip install spectramr-io torch    # everything on this page
```

The wheel is for Linux on x86-64 with Python 3.12 or newer. It already contains the CUDA code, so the
same wheel runs with or without a GPU and you do not need the CUDA toolkit.

## Read and write files

`load` returns the array and the file's metadata. The format comes from the suffix.

```python
import numpy as np
import spectramr_io as sio

volume = np.random.default_rng(0).random((8, 64, 64), dtype=np.float32)

sio.save("scan.nii.gz", volume, affine=np.eye(4))    # NIfTI needs a 4x4 affine
array, attrs = sio.load("scan.nii.gz")
print(array.shape, attrs["spacing"])

sio.save("scan.npy", volume)
first_two = sio.load("scan.npy", selector=(slice(0, 2),)).array    # reads only those slices
```

`sio.FORMATS_READ` and `sio.FORMATS_WRITE` list the formats. These cases need more than a path:

| File | Call |
|---|---|
| DICOM series | `sio.load("series_dir")`: pass the directory |
| Train on DICOM folders, without conversion | `sio.manifest_build("study", "dicom_folders")`, see [manifests](manifests.md#dicom-folders) |
| DICOM folder of several volumes | `spectramr_io.read.list_dicom("dir")` names them; `sio.load("dir", key="echo1")` |
| ISMRMRD | `sio.load("k.h5", format="ismrmrd", key="dataset")`: it shares the `.h5` suffix with plain HDF5 |
| HDF5, `.mat` or `.npz` with several arrays | `sio.load("k.h5", key="kspace")` |

A volume goes out as DICOM with `sio.save("new_dir", array, format="dicom", affine=affine)`; see
[writers](writers.md#dicom-series) for its axes and for what is copied from a source file.

`save` does not cover HDF5. Use `write_h5`:

```python
sio.write_h5("k.h5", {"kspace": np.ones((2, 4, 64, 64), np.complex64)})
one_slice = sio.load("k.h5", key="kspace", selector=(0,)).array
```

[Readers](readers.md) and [writers](writers.md) describe every format and its options.

## Make some k-space

The remaining examples use a simple object seen by four coils. The Fourier transform is centred and
orthonormal, which is what the solvers expect.

```python
import torch

H = W = 128
y, x = np.mgrid[-1 : 1 : H * 1j, -1 : 1 : W * 1j]
image = ((x / 0.7) ** 2 + (y / 0.9) ** 2 < 1) - 0.5 * ((x / 0.3) ** 2 + (y / 0.4) ** 2 < 1)
image = torch.from_numpy(image.astype(np.complex64))

corners = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
coils = np.stack([np.exp(-((x - a) ** 2 + (y - b) ** 2) + 1j * (a * x + b * y)) for a, b in corners])
coils /= np.sqrt((np.abs(coils) ** 2).sum(0))
maps = torch.from_numpy(coils.astype(np.complex64))        # (coils, H, W)


def fft2c(z):
    z = torch.fft.ifftshift(z, dim=(-2, -1))
    return torch.fft.fftshift(torch.fft.fft2(z, norm="ortho"), dim=(-2, -1))


kspace = fft2c(maps * image)                               # (coils, H, W), complex64
```

## Draw a mask

Mask functions fill an array you give them. The same `seed` and `index` always give the same mask.

```python
lines = np.zeros(H, np.uint8)
options = {"acceleration": 2.0, "center_fraction": 0.16, "density_power": 1.5}
count = sio.masks.line_mask_into("variable_density", options, lines, seed=7, index=0)

mask = torch.from_numpy(lines)[:, None].expand(H, W).float()    # one value per k-space row
undersampled = kspace * mask
```

[Masks, normalization and coils](masks-normalization-coils.md) lists the other mask families.

## Reconstruct

`solve` runs a named method. K-space is `(..., coils, H, W)`, and leading dimensions are separate
problems, so a batch of slices is one call.

```python
from spectramr_io import solvers

zero_filled = solvers.solve("zero_filled", undersampled, mask=mask, maps=maps)
result = solvers.solve("cg_sense", undersampled, mask=mask, maps=maps, mu=0.001)


def error(r):
    return float((r.image - image).norm() / image.norm())


print(result.status(), error(zero_filled), error(result))
```

Look a method up before using it:

```python
print(solvers.list_solvers())                              # the names
meta = solvers.solver_meta("l1_wavelet")
print(meta["required"], meta["parameters"]["lam"]["doc"])  # inputs, and what a parameter means
sparse = solvers.solve("l1_wavelet", undersampled, mask=mask, maps=maps, lam=0.002)
```

If you have no coil maps, estimate them from the fully sampled centre of k-space. `espirit_maps` takes
a batch:

```python
estimated = sio.espirit_maps(undersampled[None], acs_size=20)[0]    # (coils, H, W)
```

[Solvers](solvers.md) documents each method, its limits and the paper it comes from.

## Run a network over a large image in windows

```python
from spectramr_io import window

network = torch.nn.Conv2d(1, 1, 3, padding=1)
with torch.no_grad():
    output = window.sliding_window_inference_2d(
        image.abs()[None, None].contiguous(), (64, 64), network, overlap=0.5
    )
```

## Feed a PyTorch training loop

Read files in an ordinary `Dataset`. `DevicePrefetcher` then copies the next batches to the GPU while
the current one is being used.

```python
from torch.utils.data import DataLoader, Dataset


class Slices(Dataset):
    def __init__(self, path, count):
        self.path, self.count = path, count

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        return {"image": torch.from_numpy(sio.load(self.path, selector=(i,)).array)}


device = "cuda" if torch.cuda.is_available() else "cpu"
batches = DataLoader(Slices("scan.npy", 8), batch_size=4)
if device == "cuda":
    batches = sio.DevicePrefetcher(batches, device)
for batch in batches:
    print(batch["image"].shape, batch["image"].device)
```

## Train with torch or with torchio's API

Nothing here needs spectramr. The plain datasets read whole volumes, or one slice without loading
the rest of the file, and go into an ordinary `DataLoader`:

```python
sio.save("t1.nii.gz", volume, affine=np.eye(4))
volumes = sio.VolumeDataset([{"image": "t1.nii.gz"}])
slices = sio.SliceDataset(["t1.nii.gz"], axis=0)         # also .npy, and HDF5 with key=
print(len(volumes), len(slices), slices[3]["image"].shape)
```

For subjects, transforms and patches, write `sio` where torchio code writes `tio`:

```python
sio.seed(0)                                              # random transforms need a seed
subjects = [sio.Subject(t1=sio.ScalarImage("t1.nii.gz")) for _ in range(2)]
augment = sio.Compose([sio.RandomFlip(axes=(0, 1, 2)), sio.ZNormalization(), sio.RandomNoise(std=0.1)])
dataset = sio.SubjectsDataset(subjects, transform=augment)
patches = sio.Queue(dataset, max_length=8, samples_per_volume=4, sampler=sio.UniformSampler((8, 32, 32)))
for batch in sio.SubjectsLoader(patches, batch_size=4, num_workers=0):
    print(batch["t1"]["data"].shape)                     # (batch, channels, x, y, z)
```

With a GPU and a `cuda` build, give the loader the device. Worker threads then only read files, and
each batch is copied and transformed on the GPU, two batches ahead of your loop:

```python
from spectramr_io import gpu

if torch.cuda.is_available() and gpu.available():
    for batch in sio.SubjectsLoader(dataset, batch_size=2, num_workers=2, device="cuda"):
        print(batch["t1"]["data"].device)                # cuda:0
    on_gpu = augment(subjects[0].to("cuda"))             # one subject: the call runs where the data is
```

The draws are those of the CPU, and the values agree to rounding. For a flip, an affine, a bias field,
noise and gamma on 128 x 192 x 192 volumes, batch 4, an epoch took 9 ms per volume this way and 62 ms
with the transforms on 8 CPU threads (Tesla P100). Three things raise instead of moving to the CPU: a
step with no GPU form (`Lambda`, your own Python transform), `device=` on a `Queue`, and replaying the history of a subject
transformed on the GPU.

Steps on whole volumes go into the same `Compose`, on either device: `CanonicalOrientation`,
`RegisterToReference`, `NormaliseToTemplate`, `BrainExtraction`, `Deface`, `N4BiasFieldCorrection`,
`GibbsUnringing`, `SusceptibilityUnwarp`, `DiffusionMotionCorrection`, `SeriesMotionCorrection`,
`SliceTimingCorrection` and `SpatialSmoothing`. They read the images `input` and `target` unless told otherwise:

```python
at = np.array([[2.0, 0, 0, -40], [0, 2, 0, -40], [0, 0, 2, -40], [0, 0, 0, 1]])   # voxel size and position
scan = sio.Subject(input=sio.ScalarImage(tensor=torch.rand(1, 40, 40, 40), affine=at))
smooth = sio.Compose([sio.CanonicalOrientation(), sio.SpatialSmoothing(fwhm_mm=6.0)])
print(smooth(scan)["input"].data.shape)
```

An image under several names over one tensor changes under all of them, when no step before it changed
them. `target` is always an image of its own.

### Degrade images

`sio.Degrade` applies one scanner fault or acquisition limit, at a severity `theta` from 0 (none) to
1. A `(low, high)` range draws one value per image:

```python
table = sio.degradations()                               # {source: {axis: {mode: row}}}
print(len(table["physics_registry"]), table["physics_registry"]["gibbs"]["slice"])

noisy = sio.Degrade("rician", (0.2, 0.8), phase_encode_axis=-1)
thick = sio.Degrade("slice_crosstalk", 0.5, phase_encode_axis=-1, mode="multislice_2d",
                    geometry={"slice_thickness_mm": 1.0})
degraded = sio.Compose([noisy, thick])(subjects[0])
print(degraded.history[0].theta, degraded.history[0].seed)
```

`phase_encode_axis` is `-2` for the first spatial axis of the image and `-1` for the second; the
slices run along the third. `mode="slice"` degrades each slice on its own, `"multislice_2d"` and
`"volume_3d"` the image as one volume acquired that way. Voxel sizes come from the affine.

A row of the table names the `options` of an axis (`axis_kwargs=`), the `inputs` it reads and what it
`requires`. An input is an image of the subject, by name, or an array:

```python
maps = {"qmaps": {"t1": "t1_map", "t2": "t2_map", "pd": "pd_map"}}
inversion = sio.Degrade("imperfect_inversion", 0.5, phase_encode_axis=-1, inputs=maps,
                        axis_kwargs={"ti_ms": 900.0})
```

An image named there is not degraded itself. On CUDA it must reach `Degrade` as it was loaded, through
`SubjectsLoader(device="cuda")`: the kernels plan from its values on the host, and the device's are
never copied back. An axis that needs coils, a complex image or a map raises when it is missing.

### Differences from torchio

It covers a subset of torchio. The differences:

- **Seeds.** Draws come from `sio.seed`, or from `sio.draw_scope(...)`, never from `torch.manual_seed`,
  so the values differ from torchio's. A loader gives the same batches for any number of workers.
- **Workers are threads.** `num_workers` starts no processes.
- `sio.transforms` does not exist: use `sio.RandomFlip`, not `tio.transforms.RandomFlip`.

## Use the GPU

The tensors decide where the work runs. Move them, and the same call runs on CUDA:

```python
if torch.cuda.is_available():
    result = solvers.solve(
        "cg_sense", undersampled.cuda(), mask=mask.cuda(), maps=maps.cuda(), mu=0.001
    )
    print(result.image.device)
```

A function without a CUDA version raises an error. It never moves your data to the CPU unasked.

## Good to know

- **No gradients.** These functions are not differentiable. An input that requires a gradient raises,
  so call them outside the part you train through, or `detach()` first.
- **Errors instead of guesses.** An unknown format, option or method name raises and says what is
  allowed.
- **Threads.** Most CPU functions take `threads=`. Set `RAYON_NUM_THREADS` to limit the whole process, for
  example inside `DataLoader` workers.
- **Research only.** This is not a medical device.
