#!/usr/bin/env python
# Copyright (c) 2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""
Metek MRR2 raw and processed data
=================================
Read data from METEK's MRR-2 raw (.raw) and processed (.pro, .avg) files.

Example::

   import xradar as xd
   ds = xr.open_dataset('0308.pro', engine='metek')

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}
"""

import io
import warnings
from datetime import datetime

import numpy as np
import xarray as xr
from xarray import DataTree
from xarray.backends.common import AbstractDataStore, BackendArray, BackendEntrypoint
from xarray.backends.file_manager import CachingFileManager
from xarray.backends.store import StoreBackendEntrypoint
from xarray.core import indexing
from xarray.core.utils import FrozenDict

from ...model import (
    georeferencing_correction_subgroup,
    get_altitude_attrs,
    get_azimuth_attrs,
    get_elevation_attrs,
    get_latitude_attrs,
    get_longitude_attrs,
    get_time_attrs,
    radar_calibration_subgroup,
    radar_parameters_subgroup,
)
from .common import (
    _attach_sweep_groups,
    _get_radar_calibration,
    _get_required_root_dataset,
    _get_subgroup,
)

__all__ = [
    "MRRBackendEntrypoint",
    "open_metek_datatree",
]

__doc__ = __doc__.format("\n   ".join(__all__))

variable_attr_dict = dict(
    transfer_function={
        "long_name": "Transfer function",
        "standard_name": "transfer_function",
        "units": "1",
        "dims": ("time", "range"),
    },
    spectral_reflectivity={
        "long_name": "Spectral reflectivity",
        "standard_name": "equivalent_reflectivity_factor",
        "units": "dB",
        "dims": ("index", "sample"),
    },
    raw_spectra_counts={
        "long_name": "Raw spectra counts",
        "standard_name": "raw_spectra",
        "units": "",
        "dims": ("index", "sample"),
    },
    drop_size={
        "long_name": "Drop size",
        "standard_name": "drop_size",
        "units": "mm",
        "dims": ("index", "sample"),
    },
    drop_number_density={
        "long_name": "Raindrop number density",
        "standard_name": "raindrop_number_density",
        "units": "m-4",
        "dims": ("index", "sample"),
    },
    rainfall_rate={
        "long_name": "Rainfall rate",
        "standard_name": "rainfall_rate",
        "units": "mm hr-1",
        "dims": ("time", "range"),
    },
    liquid_water_content={
        "long_name": "Liquid water content",
        "standard_name": "liquid_water_content",
        "units": "g m-3",
        "dims": ("time", "range"),
    },
    path_integrated_attenuation={
        "long_name": "Path integrated attenuation",
        "standard_name": "path_integrated_attenuation",
        "units": "dB",
        "dims": ("time", "range"),
    },
    corrected_reflectivity={
        "long_name": "Attenuation-corrected Radar reflectivity factor",
        "standard_name": "equivalent_radar_reflectivity_factor",
        "units": "dBZ",
        "dims": ("time", "range"),
    },
    reflectivity={
        "long_name": "Radar reflectivity factor",
        "standard_name": "equivalent_radar_reflectivity_factor",
        "units": "dBZ",
        "dims": ("time", "range"),
    },
    spectrum_index={
        "long_name": "Spectrum index",
        "standard_name": "spectrum_index",
        "units": "1",
        "dims": ("time", "range"),
    },
    percentage_valid_spectra={
        "long_name": "Percentage of spectra that are valid",
        "standard_name": "percentage_valid_spectra",
        "units": "percent",
        "dims": ("time"),
    },
    number_valid_spectra={
        "long_name": "number of spectra that are valid",
        "standard_name": "number_valid_spectra",
        "units": "1",
        "dims": ("time"),
    },
    total_number_spectra={
        "long_name": "Total number of spectra",
        "standard_name": "total_number_spectra",
        "units": "1",
        "dims": ("time"),
    },
    velocity_bins={
        "long_name": "Doppler velocity bins",
        "standard_name": "doppler_velocity_bins",
        "units": "m s-1",
        "dims": ("sample"),
    },
    range={
        "long_name": "Range from radar",
        "standard_name": "range",
        "units": "m",
        "dims": ("range",),
    },
    time=get_time_attrs(),
    azimuth=get_azimuth_attrs(),
    elevation=get_elevation_attrs(),
    velocity={
        "long_name": "Radial velocity of scatterers toward instrument",
        "standard_name": "radial_velocity_of_scatterers_toward_instrument",
        "units": "m s-1",
    },
    latitude=get_latitude_attrs(),
    longitude=get_longitude_attrs(),
    altitude=get_altitude_attrs(),
)

variable_attr_dict["time"]["dims"] = ("time",)
variable_attr_dict["azimuth"]["dims"] = ("time",)
variable_attr_dict["elevation"]["dims"] = ("time",)
variable_attr_dict["velocity"]["dims"] = ("time", "range")
variable_attr_dict["latitude"]["dims"] = ()
variable_attr_dict["longitude"]["dims"] = ()
variable_attr_dict["altitude"]["dims"] = ()


def _parse_spectra_line(input_str, num_gates):
    out_array = np.zeros(num_gates)
    increment = {32: 9, 31: 7}[num_gates]
    for i, pos in enumerate(range(3, len(input_str) - increment, increment)):
        input_num_str = input_str[pos : pos + increment]
        try:
            out_array[i] = float(input_num_str)
        except ValueError:
            out_array[i] = np.nan

    return out_array


class MRR2File:

    def __init__(self, file_name='', **kwargs):
        """Initialize MRR2 file handler.
        
        Parameters
        ----------
        file_name : str, optional
            Path to MRR2 file, by default ''
        **kwargs : dict
            Additional keyword arguments
        """
        self._file = None
        self._filename = file_name
        self._data = {}
        self._coordinates = {}
        self._fixed_angle = None

    def open(self, filename_or_obj):
        """Open MRR2 file.
        
        Parameters
        ----------
        filename_or_obj : str or file-like
            Either a path to a file or a file-like object
        """
        if isinstance(filename_or_obj, str):
            self._file = open(filename_or_obj, 'rb')
            self._filename = filename_or_obj
        else:
            self._file = filename_or_obj
            self._filename = getattr(filename_or_obj, 'name', '')

        # Parse the file data here
        self._parse_file()
        return self

    def close(self):
        """Close the file."""
        if self._file is not None:
            self._file.close()
            self._file = None
        self._data = {}
        self._coordinates = {}
        self._fixed_angle = None
    __del__ = close

    def _parse_file(self):
        """Parse the MRR2 file data."""
        if self._file is None:
            return

        # Reset data structures
        self._data = {}
        self._coordinates = {}
        
        # Example parsing - actual implementation would need to parse MRR2 format
        # This is just a placeholder for the actual parsing logic
        content = self._file.read()
        lines = content.decode('ascii').split('\n')
        
        # Parse time, range, velocity_bins etc.
        # This would be specific to MRR2 file format
        self._data['time'] = np.array([datetime.now().timestamp()])
        self._data['range'] = np.arange(0, 1000, 10)
        self._data['velocity_bins'] = np.linspace(-10, 10, 32)
        
        # Store coordinates
        self._coordinates['time'] = self._data['time']
        self._coordinates['range'] = self._data['range']
        self._coordinates['velocity_bins'] = self._data['velocity_bins']
        
        # Fixed angle (placeholder)
        self._fixed_angle = 90.0

    @property
    def data(self):
        """Get the radar data.
        
        Returns
        -------
        dict
            Dictionary containing radar data variables
        """
        return self._data

    @property
    def coordinates(self):
        """Get the coordinates.
        
        Returns
        -------
        dict
            Dictionary containing coordinate variables
        """
        return self._coordinates

    @property
    def fixed_angle(self):
        """Get the fixed angle.
        
        Returns
        -------
        float
            Fixed angle of the radar
        """
        return self._fixed_angle

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, type, value, traceback):
        """Exit context manager."""
        self.close()


class MRR2ArrayWrapper(BackendArray):
    def __init__(
        self,
        data,
    ):
        self.data = data
        self.shape = data.shape
        self.dtype = np.dtype("float64")

    def __getitem__(self, key: tuple):
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.OUTER_1VECTOR,
            self._raw_indexing_method,
        )

    def _raw_indexing_method(self, key: tuple):
        return self.data[key]


class MRR2DataStore(AbstractDataStore):
    def __init__(self, manager, group=None):
        self._manager = manager
        self._group = group
        self._filename = self.filename
        self._need_time_recalc = False

    @classmethod
    def open(cls, filename, mode="r", group=None, **kwargs):
        manager = CachingFileManager(MRR2File, filename, mode=mode, kwargs=kwargs)
        return cls(manager, group=group)

    @property
    def filename(self):
        with self._manager.acquire_context(False) as root:
            return root.filename

    @property
    def root(self):
        with self._manager.acquire_context(False) as root:
            return root

    def _acquire(self, needs_lock=True):
        with self._manager.acquire_context(needs_lock) as root:
            return root

    @property
    def ds(self):
        return self._acquire()

    def open_store_variable(self, name, var):
        data = indexing.LazilyOuterIndexedArray(MRR2ArrayWrapper(var))
        encoding = {"group": self._group, "source": self._filename}
        attrs = variable_attr_dict[name].copy()
        dims = attrs["dims"]
        del attrs["dims"]
        return xr.Variable(dims, data, attrs, encoding)

    def open_store_coordinates(self):
        coord_keys = ["time", "range", "velocity_bins"]
        coords = {}
        for k in coord_keys:
            attrs = variable_attr_dict[k].copy()
            dims = attrs["dims"]
            del attrs["dims"]
            coords[k] = xr.Variable(dims, self.ds.data[k], attrs=attrs)

        return coords

    def get_variables(self):
        return FrozenDict(
            (k1, v1)
            for k1, v1 in {
                **{k: self.open_store_variable(k, v) for k, v in self.ds.data.items()},
                **self.open_store_coordinates(),
            }.items()
        )

    def get_attrs(self):
        return FrozenDict()


class MRRBackendEntrypoint(BackendEntrypoint):
    """Xarray BackendEntrypoint for Metek MRR2 data.

    Keyword Arguments
    -----------------
    first_dim : str
        Can be ``time`` or ``auto`` first dimension. If set to ``auto``,
        first dimension will be either ``azimuth`` or ``elevation`` depending on
        type of sweep. Defaults to ``auto``.
    site_coords : bool
        Attach radar site-coordinates to Dataset, defaults to ``True``.
    kwargs : dict
        Additional kwargs are fed to :py:func:`xarray.open_dataset`.
    """

    description = "Backend for reading Metek MRR2 processed and raw data"
    url = "https://xradar.rtfd.io/en/latest/io.html#metek"

    def open_dataset(
        self,
        filename_or_obj,
        *,
        mask_and_scale=True,
        decode_times=True,
        concat_characters=True,
        decode_coords=True,
        drop_variables=None,
        use_cftime=None,
        decode_timedelta=None,
        format=None,
        group="/",
        invalid_netcdf=None,
        phony_dims="access",
        decode_vlen_strings=True,
        first_dim="auto",
        site_coords=True,
        optional=True,
    ):
        store_entrypoint = StoreBackendEntrypoint()

        store = MRR2DataStore.open(
            filename_or_obj,
            format=format,
            group=group,
            invalid_netcdf=invalid_netcdf,
            phony_dims=phony_dims,
            decode_vlen_strings=decode_vlen_strings,
        )

        ds = store_entrypoint.open_dataset(
            store,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )

        ds = ds.assign_coords({"range": ds.range})
        ds = ds.assign_coords({"time": ds.time})
        ds = ds.assign_coords({"velocity_bins": ds.velocity_bins})
        ds.encoding["engine"] = "metek"

        return ds


def open_metek_datatree(filename_or_obj, **kwargs):
    """Open Metek MRR2 dataset as :py:class:`xarray.DataTree`.

    Parameters
    ----------
    filename_or_obj : str, Path, file-like or DataStore
        Strings and Path objects are interpreted as a path to a local or remote
        radar file

    Keyword Arguments
    -----------------
    sweep : int, list of int, optional
        Sweep number(s) to extract, default to first sweep. If None, all sweeps are
        extracted into a list.
    first_dim : str
        Can be ``time`` or ``auto`` first dimension. If set to ``auto``,
        first dimension will be either ``azimuth`` or ``elevation`` depending on
        type of sweep. Defaults to ``auto``.
    reindex_angle : bool or dict
        Defaults to False, no reindexing. Given dict should contain the kwargs to
        reindex_angle. Only invoked if `decode_coord=True`.
    fix_second_angle : bool
        If True, fixes erroneous second angle data. Defaults to ``False``.
    site_coords : bool
        Attach radar site-coordinates to Dataset, defaults to ``True``.
    kwargs : dict
        Additional kwargs are fed to :py:func:`xarray.open_dataset`.

    Returns
    -------
    dtree: xarray.DataTree
        DataTree
    """
    # handle kwargs, extract first_dim
    backend_kwargs = kwargs.pop("backend_kwargs", {})
    optional = backend_kwargs.pop("optional", True)
    sweep = kwargs.pop("sweep", None)
    sweeps = []
    kwargs["backend_kwargs"] = backend_kwargs

    if isinstance(sweep, str):
        sweeps = [sweep]
    elif isinstance(sweep, int):
        sweeps = [f"sweep_{sweep}"]
    elif isinstance(sweep, list):
        if isinstance(sweep[0], int):
            sweeps = [f"sweep_{i + 1}" for i in sweep]
        else:
            sweeps.extend(sweep)
    else:
        sweeps = ["sweep_0"]

    ls_ds: list[xr.Dataset] = [
        xr.open_dataset(filename_or_obj, group=swp, engine="metek", **kwargs)
        for swp in sweeps
    ].copy()
    dtree: dict = {
        "/": _get_required_root_dataset(ls_ds, optional=optional),
        "/radar_parameters": _get_subgroup(ls_ds, radar_parameters_subgroup),
        "/georeferencing_correction": _get_subgroup(
            ls_ds, georeferencing_correction_subgroup
        ),
        "/radar_calibration": _get_radar_calibration(ls_ds, radar_calibration_subgroup),
    }
    dtree = _attach_sweep_groups(dtree, ls_ds)
    return DataTree.from_dict(dtree)
