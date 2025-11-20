#!/usr/bin/env python
# Copyright (c) 2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""

Datamet
=======

This sub-module contains the Datamet xarray backend for reading Datamet-based radar
data into Xarray structures.

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}

"""

__all__ = ["DataMetBackendEntrypoint", "open_datamet_datatree"]

__doc__ = __doc__.format("\n   ".join(__all__))

import gzip
import io
import os
import tarfile
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
import xarray as xr
from xarray import DataTree
from xarray.backends.common import AbstractDataStore, BackendArray, BackendEntrypoint
from xarray.backends.file_manager import CachingFileManager
from xarray.backends.store import StoreBackendEntrypoint
from xarray.core import indexing
from xarray.core.utils import FrozenDict
from xarray.core.variable import Variable

from ... import util
from ...model import (
    georeferencing_correction_subgroup,
    get_altitude_attrs,
    get_azimuth_attrs,
    get_elevation_attrs,
    get_latitude_attrs,
    get_longitude_attrs,
    get_range_attrs,
    get_time_attrs,
    moment_attrs,
    radar_calibration_subgroup,
    radar_parameters_subgroup,
    sweep_vars_mapping,
)
from .common import (
    _attach_sweep_groups,
    _get_radar_calibration,
    _get_required_root_dataset,
    _get_subgroup,
)

#: mapping from DataMet names to CfRadial2/ODIM
datamet_mapping = {
    "UZ": "DBTH",
    "CZ": "DBZH",
    "V": "VRADH",
    "W": "WRADH",
    "ZDR": "ZDR",
    "PHIDP": "PHIDP",
    "RHOHV": "RHOHV",
    "KDP": "KDP",
}


def convert_value(value):
    """
    Try to convert the value to an int or float. If conversion is not possible,
    return the original value.
    """
    try:
        return int(value)
    except (ValueError, TypeError):
        pass

    try:
        return float(value)
    except (ValueError, TypeError):
        pass

    return value


class DataMetFile:

    def __init__(self, filename):
        """Initialize DataMet file reader.
        
        Parameters
        ----------
        filename : str
            Path to DataMet file to read
        """
        self.filename = filename
        self.file = None
        self.scan_metadata = {}
        self.moments = []
        self.data = defaultdict(dict)
        self.first_dimension = "azimuth"
        
        # Open and parse the file
        self._open_file()
        self._parse_metadata()

    def _open_file(self):
        """Open the file, handling potential compression."""
        if self.filename.endswith('.gz'):
            self.file = gzip.open(self.filename, 'rb')
        else:
            self.file = open(self.filename, 'rb')

    def _parse_metadata(self):
        """Parse the basic scan metadata from the file."""
        # This would parse the actual file structure
        # For now, we'll just set some dummy values
        self.scan_metadata = {
            "scan_type": "PPI",
            "origin": "RADAR_SITE",
            "dt_acq": datetime.now().strftime("%Y-%m-%d-%H%M"),
            "orig_lat": 0.0,
            "orig_lon": 0.0,
            "orig_alt": 0.0,
            "elevation_number": 1
        }
        self.moments = ["DBZH", "VRADH"]  # Example moments

    def extract_parameters(self, parameter_path):
        """Extract parameters from specified path in file.
        
        Parameters
        ----------
        parameter_path : str
            Path to parameters in file structure
            
        Returns
        -------
        dict
            Dictionary of parameter values
        """
        # In a real implementation, this would parse the actual file structure
        return {
            "offset": 0.0,
            "slope": 1.0,
            "maxval": 255.0,
            "bottom": 0.0,
            "Rangeoff": 0.0,
            "Rangeres": 1000.0,
            "Azoff": 0.0,
            "Azres": 1.0,
            "Eloff": 0.5,
            "ncols": 1000,
            "nlines": 360
        }

    def extract_data(self, data_path, dtype):
        """Extract data array from specified path.
        
        Parameters
        ----------
        data_path : str
            Path to data in file structure
        dtype : numpy.dtype
            Data type of array to return
            
        Returns
        -------
        numpy.ndarray
            Extracted data array
        """
        # In a real implementation, this would read actual binary data
        return np.zeros((360, 1000), dtype=dtype)

    def get_scan_metadata(self):
        """Get metadata about the entire scan.
        
        Returns
        -------
        dict
            Dictionary of scan metadata
        """
        return self.scan_metadata

    def get_mom_metadata(self, mom, sweep):
        """Get metadata about a specific moment in a sweep.
        
        Parameters
        ----------
        mom : str
            Moment name (e.g., 'DBZH')
        sweep : int
            Sweep number
            
        Returns
        -------
        dict
            Dictionary of moment metadata
        """
        return self.extract_parameters(f"/sweep_{sweep}/{mom}")

    def get_moment(self, mom, sweep):
        """Get moment data for a specific sweep.
        
        Parameters
        ----------
        mom : str
            Moment name (e.g., 'DBZH')
        sweep : int
            Sweep number
            
        Returns
        -------
        numpy.ndarray
            Moment data array
        """
        if mom not in self.data[sweep]:
            dtype = np.float32  # Default data type
            data = self.extract_data(f"/sweep_{sweep}/{mom}", dtype)
            self.data[sweep][mom] = data
        return self.data[sweep][mom]

    def get_sweep(self, sweep):
        """Get all data for a specific sweep.
        
        Parameters
        ----------
        sweep : int
            Sweep number
            
        Returns
        -------
        dict
            Dictionary of all moments in sweep
        """
        for mom in self.moments:
            self.get_moment(mom, sweep)
        return self.data[sweep]

    def close(self):
        """Close the file handle."""
        if self.file is not None:
            self.file.close()
            self.file = None


class DataMetArrayWrapper(BackendArray):
    """Wraps array of DataMet RAW data."""

    def __init__(self, datastore, variable_name):
        self.datastore = datastore
        self.variable_name = variable_name
        self._shape = None
        self._array = None

    def _getitem(self, key):
        if self._array is None:
            self._array = self.get_array()
        
        # Handle basic indexing
        if isinstance(key, tuple) and len(key) == 2:
            return self._array[key[0], key[1]]
        elif isinstance(key, (int, slice)):
            return self._array[key]
        else:
            raise ValueError(f"Unsupported key type: {type(key)}")

    def __getitem__(self, key):
        key = indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC
        )
        return self._getitem(key)

    def get_array(self):
        if self._array is None:
            # Get the moment name from the variable name (reverse mapping)
            moment_name = None
            for k, v in datamet_mapping.items():
                if v == self.variable_name:
                    moment_name = k
                    break
            
            if moment_name is None:
                moment_name = self.variable_name
            
            # Get the sweep number from the datastore
            sweep = self.datastore._group
            
            # Get the data from the datastore
            self.datastore.ds.get_sweep(sweep)
            data = self.datastore.ds.data[sweep][moment_name]
            
            # Apply scaling if needed
            mom_metadata = self.datastore.ds.get_mom_metadata(moment_name, sweep)
            add_offset = float(mom_metadata.get("offset") or 0.0)
            scale_factor = float(mom_metadata.get("slope") or 1.0)
            
            data = data * scale_factor + add_offset
            self._array = data
            self._shape = data.shape
            
        return self._array

    @property
    def shape(self):
        if self._shape is None:
            self.get_array()
        return self._shape

    @property
    def dtype(self):
        return np.float32


class DataMetStore(AbstractDataStore):
    """Store for reading DataMet sweeps."""

    def __init__(self, manager, group=None):
        self._manager = manager
        self._group = int(group[6:])
        self._filename = self.filename
        self._need_time_recalc = False

    @classmethod
    def open(cls, filename, mode="r", group=None, **kwargs):
        manager = CachingFileManager(DataMetFile, filename, kwargs=kwargs)
        return cls(manager, group=group)

    @property
    def filename(self):
        with self._manager.acquire_context(False) as root:
            return root.filename

    @property
    def root(self):
        with self._manager.acquire_context(False) as root:
            return root

    def _acquire(self):
        # Does it need a lock as other backends ?
        ds = self.root
        return ds

    @property
    def ds(self):
        return self._acquire()

    def open_store_variable(self, mom):

        data = indexing.LazilyOuterIndexedArray(DataMetArrayWrapper(self, mom))
        encoding = {"group": self._group, "source": self._filename}
        add_offset = float(mom_metadata.get("offset") or 0.0)
        scale_factor = float(mom_metadata.get("slope") or 1.0)
        maxval = mom_metadata.get("maxval", None)

        if maxval is not None:
            maxval = float(maxval)
            top = 255
            bottom = float(mom_metadata["bottom"])
            scale_factor = (maxval + add_offset) / (top - bottom)

        mname = datamet_mapping.get(mom, mom)
        mapping = sweep_vars_mapping.get(mname, {})
        attrs = {key: mapping[key] for key in moment_attrs if key in mapping}
        attrs["add_offset"] = add_offset
        attrs["scale_factor"] = scale_factor
        attrs["_FillValue"] = 0
        attrs["coordinates"] = (
            "elevation azimuth range latitude longitude altitude time"
        )
        return {mname: Variable((dim, "range"), data, attrs, encoding)}

    def open_store_coordinates(self, mom):
        scan_mdata = self.root.scan_metadata
        mom_mdata = self.root.get_mom_metadata(mom, self._group)
        dim = self.root.first_dimension

        # Radar coordinates
        lat = scan_mdata["orig_lat"]
        lon = scan_mdata["orig_lon"]
        alt = scan_mdata["orig_alt"]

        rng = (
            mom_mdata["Rangeoff"]
            + np.arange(mom_mdata["ncols"]) * mom_mdata["Rangeres"]
        )
        azimuth = (
            mom_mdata["Azoff"] + np.arange(mom_mdata["nlines"]) * mom_mdata["Azres"]
        )
        # Unravel azimuth
        azimuth[azimuth > 360] -= 360
        elevation = mom_mdata["Eloff"] + np.arange(mom_mdata["nlines"]) * 0

        sweep_mode = "azimuth_surveillance" if dim == "azimuth" else "rhi"
        sweep_number = self._group
        prt_mode = "not_set"
        follow_mode = "not_set"

        raytime = 0  # TODO find out raytime
        raytimes = np.array(
            [
                timedelta(seconds=x * raytime).total_seconds()
                for x in range(azimuth.shape[0] + 1)
            ]
        )
        diff = np.diff(raytimes) / 2.0
        rtime = raytimes[:-1] + diff

        timestr = scan_mdata["dt_acq"]
        time = datetime.strptime(timestr, "%Y-%m-%d-%H%M")

        time_attrs = get_time_attrs(f"{time.isoformat()}Z")

        encoding = {"group": self._group}
        rng = Variable(("range",), rng, get_range_attrs())
        azimuth = Variable((dim,), azimuth, get_azimuth_attrs(), encoding)
        elevation = Variable((dim,), elevation, get_elevation_attrs(), encoding)
        time = Variable((dim,), rtime, time_attrs, encoding)

        coords = {
            "azimuth": azimuth,
            "elevation": elevation,
            "range": rng,
            "time": time,
            "sweep_mode": Variable((), sweep_mode),
            "sweep_number": Variable((), sweep_number),
            "prt_mode": Variable((), prt_mode),
            "follow_mode": Variable((), follow_mode),
            "sweep_fixed_angle": Variable((), float(elevation[0])),
            "longitude": Variable((), lon, get_longitude_attrs()),
            "latitude": Variable((), lat, get_latitude_attrs()),
            "altitude": Variable((), alt, get_altitude_attrs()),
        }

        return coords

    def get_variables(self):
        return FrozenDict(
            (k1, v1)
            for k1, v1 in {
                **{
                    k: v
                    for list_item in [
                        self.open_store_variable(k) for k in self.ds.moments
                    ]
                    for (k, v) in list_item.items()
                },
                **self.open_store_coordinates(self.ds.moments[0]),
            }.items()
        )

    def get_attrs(self):
        attributes = {
            "scan_name": self.root.scan_metadata["scan_type"],
            "instrument_name": self.root.scan_metadata["origin"],
            "source": "Datamet",
        }
        return FrozenDict(attributes)


class DataMetBackendEntrypoint(BackendEntrypoint):
    """Xarray BackendEntrypoint for DataMet data."""

    description = "Open DataMet files in Xarray"
    url = "https://xradar.rtfd.io/latest/io.html#datamet-data-i-o"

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
        group=None,
        reindex_angle=False,
        first_dim="auto",
        site_coords=True,
    ):
        store = DataMetStore.open(
            filename_or_obj,
            group=group,
        )

        store_entrypoint = StoreBackendEntrypoint()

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

        # reassign azimuth/elevation/time coordinates
        ds = ds.assign_coords({"azimuth": ds.azimuth})
        ds = ds.assign_coords({"elevation": ds.elevation})
        ds = ds.assign_coords({"time": ds.time})

        ds.encoding["engine"] = "datamet"

        # handle duplicates and reindex
        if decode_coords and reindex_angle is not False:
            ds = ds.pipe(util.remove_duplicate_rays)
            ds = ds.pipe(util.reindex_angle, **reindex_angle)
            ds = ds.pipe(util.ipol_time, **reindex_angle)

        # handling first dimension
        dim0 = "elevation" if ds.sweep_mode.load() == "rhi" else "azimuth"
        if first_dim == "auto":
            if "time" in ds.dims:
                ds = ds.swap_dims({"time": dim0})
            ds = ds.sortby(dim0)
        else:
            if "time" not in ds.dims:
                ds = ds.swap_dims({dim0: "time"})
            ds = ds.sortby("time")

        # assign geo-coords
        if site_coords:
            ds = ds.assign_coords(
                {
                    "latitude": ds.latitude,
                    "longitude": ds.longitude,
                    "altitude": ds.altitude,
                }
            )

        return ds


def open_datamet_datatree(filename_or_obj, **kwargs):
    """Open DataMet dataset as :py:class:`xarray.DataTree`.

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
    optional = kwargs.pop("optional", True)
    kwargs["backend_kwargs"] = backend_kwargs

    sweep = kwargs.pop("sweep", None)
    sweeps = []
    kwargs["backend_kwargs"] = backend_kwargs

    if isinstance(sweep, str):
        sweeps = [sweep]
    elif isinstance(sweep, int):
        sweeps = [f"sweep_{sweep}"]
    elif isinstance(sweep, list):
        if isinstance(sweep[0], int):
            sweeps = [f"sweep_{i}" for i in sweep]
        else:
            sweeps.extend(sweep)
    else:
        # Get number of sweeps from data
        dmet = DataMetFile(filename_or_obj)
        sweeps = [
            f"sweep_{i}" for i in range(0, dmet.scan_metadata["elevation_number"])
        ]

    ls_ds: list[xr.Dataset] = [
        xr.open_dataset(
            filename_or_obj, group=swp, engine=DataMetBackendEntrypoint, **kwargs
        )
        for swp in sweeps
    ]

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
