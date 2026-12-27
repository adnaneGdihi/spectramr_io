"""Synthetic file writers for tests of the readers, shared by spectramr_io and spectraMR.

:mod:`~spectramr_io.testing.twix` writes Siemens TWIX (VD/VE and VB) measurements,
:mod:`~spectramr_io.testing.bruker` Bruker ParaVision experiments,
:mod:`~spectramr_io.testing.dicom` DICOM Part 10 files and series (needs pydicom),
:mod:`~spectramr_io.testing.philips` Philips list/data exports,
:mod:`~spectramr_io.testing.ge` GE P-files and
:mod:`~spectramr_io.testing.ismrmrd` ISMRMRD HDF5 files (needs h5py). An absent optional package
raises ``ImportError`` naming it when a writer that needs it is called, never at import.
Nothing in ``spectramr_io`` imports this package.
"""

from spectramr_io.testing import bruker, dicom, ge, ismrmrd, philips, twix

__all__ = ["bruker", "dicom", "ge", "ismrmrd", "philips", "twix"]
