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
        self.filename = filename
        # Handle .tar.gz case
        if self.filename.endswith(".gz"):
            with gzip.open(self.filename, "rb") as gzip_file:
                tar_bytes = io.BytesIO(gzip_file.read())
            self.tarfile = tarfile.open(fileobj=tar_bytes)
        else:
            self.tarfile = tarfile.open(self.filename, "r")
        self.first_dimension = "azimuth"  # No idea if other scan types are available
        self.scan_metadata = self.get_scan_metadata()
        self.moments = self.scan_metadata["measure"]
        self.data = dict()

    def extract_parameters(self, parameter_path):
        # Extract set of parameters from a file in the tarball
        member = self.tarfile.getmember(parameter_path)
        file = self.tarfile.extractfile(member)
        labels = np.loadtxt(file, delimiter="=", dtype=str, usecols=[0])
        file.seek(0)  # Reset file pointer
        values = np.loadtxt(file, delimiter="=", dtype=str, usecols=[1])
        values = np.array(values, ndmin=1)
        labels = np.array(labels, ndmin=1)
        # Iterate over the labels and values, appending values to the appropriate label key
        parameters = defaultdict(list)
        for label, value in zip(labels, values):
            parameters[label.strip()].append(value.strip())
        parameters = dict(parameters)
        # Convert lists with a single element to individual values
        parameters = {
            k: convert_value(v[0]) if len(v) == 1 else v for k, v in parameters.items()
        }
        return parameters

    def extract_data(self, data_path, dtype):
        # Extract moment data from a file in the tarball
        member = self.tarfile.getmember(data_path + "/SCAN.dat")
        file = self.tarfile.extractfile(member)
        data = np.frombuffer(file.read(), dtype=dtype)
        return data

    def get_scan_metadata(self):
        # Get all metadata at scan level (valid for all sweeps/moments)
        navigation = self.extract_parameters(os.path.join(".", "navigation.txt"))
        archiviation = self.extract_parameters(os.path.join(".", "archiviation.txt"))
        return {**navigation, **archiviation}

    def get_mom_metadata(self, mom, sweep):
        # Get all metadata that is moment and/or sweep dependent
        # Note that DataMet uses 1-indexed but we switch to 0-indexed
        # as is done in other backends
        mom_path = os.path.join(".", mom)
        sweep_path = os.path.join(".", mom, str(sweep + 1))

        generic = self.extract_parameters(os.path.join(sweep_path, "generic.txt"))
        calibration_momlvl = self.extract_parameters(
            os.path.join(mom_path, "calibration.txt")
        )
        calibration_sweeplvl = self.extract_parameters(
            os.path.join(sweep_path, "calibration.txt")
        )
        navigation_var = self.extract_parameters(
            os.path.join(sweep_path, "navigation.txt")
        )
        return {
            **navigation_var,
            **generic,
            **calibration_sweeplvl,
            **calibration_momlvl,
        }

    def get_moment(self, mom, sweep):
        # Get the data for a moment and apply byte to float conversion
        # Note that DataMet uses 1-indexed but we switch to 0-indexed
        # as is done in other backends
        mom_path = os.path.join(".", mom, str(sweep + 0))
        mom_medata = self.get_mom_metadata(mom, sweep)

        bitplanes = 16 if mom == "PHIDP" else int(mom_medata["bitplanes"] or 8)
        nazim = int(mom_medata.get("nlines"))
        nrange = int(mom_medata.get("ncols"))

        dtype = np.uint16 if bitplanes == 16 else np.uint8
        data = self.extract_data(mom_path, dtype)
        data = np.reshape(data, (nazim, nrange))

        return data

    def get_sweep(self, sweep):
        # Get data for all moments and sweeps
        moment_names = self.moments
        if sweep not in self.data:
            self.data[sweep] = dict()

        for moment in moment_names:
            if moment not in self.data[sweep]:
                self.data[sweep][moment] = self.get_moment(moment, sweep)

    def close(self):
        pass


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
        self._group = group
        self._ds = None

    @classmethod
    def open(cls, filename, mode='r', group=None, **kwargs):
        manager = CachingFileManager(DataMetFile, filename, mode=mode)
        return cls(manager, group)

    @property
    def filename(self):
        return self._manager._opener._filename

    @property
    def root(self):
        return self._group is None

    def _acquire(self):
        if self._ds is None:
            self._ds = self._manager.acquire()
        return self._ds

    @property
    def ds(self):
        return self._acquire()

    def open_store_variable(self, mom):
        data = indexing.LazilyOuterIndexedArray(DataMetArrayWrapper(self, mom))
        attrs = moment_attrs(datamet_mapping.get(mom, mom))
        return Variable(('azimuth', 'range'), data, attrs)

    def open_store_coordinates(self, mom):
        ds = self._acquire()
        sweep = self._group
        mom_metadata = ds.get_mom_metadata(mom, sweep)
        
        # Get time coordinates
        time_str = mom_metadata.get('date') + mom_metadata.get('time')
        time = datetime.strptime(time_str, '%Y%m%d%H%M%S')
        time_data = np.array([time])
        time_attrs = get_time_attrs()
        
        # Get azimuth coordinates
        azimuth_data = np.array([float(mom_metadata.get('azimuth'))])
        azimuth_attrs = get_azimuth_attrs()
        
        # Get elevation coordinates
        elevation_data = np.array([float(mom_metadata.get('elevation'))])
        elevation_attrs = get_elevation_attrs()
        
        # Get range coordinates
        range_start = float(mom_metadata.get('range_start'))
        range_step = float(mom_metadata.get('range_step'))
        range_n = int(mom_metadata.get('ncols'))
        range_data = np.arange(range_n) * range_step + range_start
        range_attrs = get_range_attrs(range_step)
        
        return {
            'time': Variable(('time',), time_data, time_attrs),
            'azimuth': Variable(('azimuth',), azimuth_data, azimuth_attrs),
            'elevation': Variable(('elevation',), elevation_data, elevation_attrs),
            'range': Variable(('range',), range_data, range_attrs),
        }

    def get_variables(self):
        ds = self._acquire()
        variables = {}
        
        if self.root:
            # Add root variables like latitude, longitude, altitude
            scan_metadata = ds.scan_metadata
            variables.update({
                'latitude': Variable((), float(scan_metadata.get('latitude')), get_latitude_attrs()),
                'longitude': Variable((), float(scan_metadata.get('longitude')), get_longitude_attrs()),
                'altitude': Variable((), float(scan_metadata.get('altitude')), get_altitude_attrs()),
            })
        else:
            # Add moment variables and coordinates
            for mom in ds.moments:
                variables[mom] = self.open_store_variable(mom)
                variables.update(self.open_store_coordinates(mom))
        
        return variables

    def get_attrs(self):
        ds = self._acquire()
        if self.root:
            return {
                'Conventions': 'CF/Radial',
                'version': '1.0',
                'title': 'DataMet radar data',
                'institution': 'Unknown',
                'references': 'Unknown',
                'source': 'DataMet radar',
                'history': f'Created {datetime.now()} from DataMet data',
                'comment': '',
            }
        else:
            return {}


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
