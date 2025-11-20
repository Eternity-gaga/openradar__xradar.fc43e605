#!/usr/bin/env python
# Copyright (c) 2023-2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""
CfRadial1 Output
================

This sub-module contains the writer for export of CfRadial1-based radar
data.

Example::

    import xradar as xd
    xd.io.to_cfradial1(dtree, filename, calibs=True)

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}
"""

__all__ = [
    "to_cfradial1",
]

__doc__ = __doc__.format("\n   ".join(__all__))

from importlib.metadata import version

import numpy as np
import xarray as xr


def _calib_mapper(calib_params):
    """
    Map calibration parameters to a new dataset format.

    Parameters
    ----------
    calib_params: xarray.Dataset
        Calibration parameters dataset.

    Returns
    -------
    xarray.Dataset
        New dataset with mapped calibration parameters.
    """
    new_data_vars = {}
    for var in calib_params.data_vars:
        data_array = calib_params[var]
        new_data_vars["r_calib_" + var] = xr.DataArray(
            data=data_array.data[np.newaxis, ...],
            dims=["r_calib"] + list(data_array.dims),
            coords={"r_calib": [0]},
            attrs=data_array.attrs,
        )
    radar_calib_renamed = xr.Dataset(new_data_vars)
    radar_calib_renamed = radar_calib_renamed.drop_vars("r_calib", errors="ignore")
    return radar_calib_renamed


def _main_info_mapper(dtree):
    """
    Map main radar information from a radar xarray dataset.

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree.

    Returns
    -------
    xarray.Dataset
        Dataset containing the mapped radar information.
    """
    dataset = dtree.root.to_dataset()
    dataset = dataset.drop_vars("sweep_group_name", errors="ignore")

    # Rename "sweep_fixed_angle" to "fixed_angle" if it exists
    if "sweep_fixed_angle" in dataset:
        dataset = dataset.rename({"sweep_fixed_angle": "fixed_angle"})

    return dataset


def _variable_mapper(dtree, dim0=None):
    """
    Map radar variables for different sweep groups.

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree.
    dim0: str
        Either `azimuth` or `elevation`

    Returns
    -------
    xarray.Dataset
        Dataset containing mapped radar variables.
    """

    sweep_info = _sweep_info_mapper(dtree)
    vol_info = _main_info_mapper(dtree)
    if "fixed_angle" in vol_info:
        vol_info = vol_info.drop_vars("fixed_angle")
    sweep_datasets = []
    for grp in dtree.groups:
        if "sweep" in grp:
            data = dtree[grp].to_dataset()

            # handling first dimension
            if dim0 is None:
                dim0 = (
                    "elevation"
                    if data.sweep_mode.load().astype(str) == "rhi"
                    else "azimuth"
                )
                if dim0 not in data.dims:
                    dim0 = "time"
                    assert dim0 in data.dims

            # swap dims, if needed
            if dim0 != "time" and dim0 in data.dims:
                data = data.swap_dims({dim0: "time"})

            # sort in any case
            data = data.sortby("time")

            data = data.drop_vars(["x", "y", "z"], errors="ignore")

            # Convert to a dataset and append to the list
            sweep_datasets.append(data)

    # need to use combine_by_coords to correctly test for
    # incompatible attrs on DataArray's
    result_dataset = xr.combine_by_coords(
        sweep_datasets,
        data_vars="all",
        compat="no_conflicts",
        join="outer",
        coords="minimal",
        combine_attrs="no_conflicts",
    )

    drop_variables = [
        "sweep_fixed_angle",
        "sweep_number",
        "sweep_mode",
        "prt_mode",
        "follow_mode",
    ]
    result_dataset = result_dataset.drop_vars(drop_variables, errors="ignore")

    drop_coords = ["latitude", "longitude", "altitude", "spatial_ref", "crs_wkt"]
    result_dataset = result_dataset.drop_vars(drop_coords, errors="ignore")

    result_dataset = result_dataset.update(sweep_info)
    sweep_indices = calculate_sweep_indices(dtree, result_dataset)
    result_dataset = result_dataset.update(sweep_indices)
    result_dataset = result_dataset.reset_coords(["elevation", "azimuth"])
    result_dataset = result_dataset.update(vol_info)
    return result_dataset


def _sweep_info_mapper(dtree):
    """
    Extract specified sweep information variables from a radar xarray.DataTree

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree.

    Returns
    -------
    xarray.Dataset
        Dataset containing the specified sweep information variables.
    """
    sweep_numbers = []
    sweep_modes = []
    fixed_angles = []
    sweep_fixed_angles = []
    prt_modes = []
    follow_modes = []

    for group_name in dtree.groups:
        if "sweep" in group_name:
            sweep_group = dtree[group_name]
            sweep_numbers.append(sweep_group.sweep_number.values[0])
            sweep_modes.append(sweep_group.sweep_mode.values[0])
            if "fixed_angle" in sweep_group:
                fixed_angles.append(sweep_group.fixed_angle.values[0])
            if "sweep_fixed_angle" in sweep_group:
                sweep_fixed_angles.append(sweep_group.sweep_fixed_angle.values[0])
            if "prt_mode" in sweep_group:
                prt_modes.append(sweep_group.prt_mode.values[0])
            if "follow_mode" in sweep_group:
                follow_modes.append(sweep_group.follow_mode.values[0])

    dataset = xr.Dataset()
    dataset["sweep_number"] = xr.DataArray(sweep_numbers, dims=("sweep",))
    dataset["sweep_mode"] = xr.DataArray(sweep_modes, dims=("sweep",))
    
    if fixed_angles:
        dataset["fixed_angle"] = xr.DataArray(fixed_angles, dims=("sweep",))
    if sweep_fixed_angles:
        dataset["sweep_fixed_angle"] = xr.DataArray(sweep_fixed_angles, dims=("sweep",))
    if prt_modes:
        dataset["prt_mode"] = xr.DataArray(prt_modes, dims=("sweep",))
    if follow_modes:
        dataset["follow_mode"] = xr.DataArray(follow_modes, dims=("sweep",))

    return dataset


def calculate_sweep_indices(dtree, dataset=None):
    """
    Calculate sweep start and end ray indices for elevation
    values in a radar dataset.

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree containing elevation values for different sweep groups.
    dataset: xarray.Dataset, optional
        An optional dataset to which the calculated indices will be added.
        If None, a new dataset will be created.

    Returns:
    xarray.Dataset
        Dataset with sweep start and end ray indices.
    """
    if dataset is None:
        dataset = xr.Dataset()
    
    # Get all sweep groups
    sweep_groups = [s for s in dtree.groups if "sweep" in s]
    num_sweeps = len(sweep_groups)
    
    # Initialize arrays for indices
    start_indices = np.zeros(num_sweeps, dtype=int)
    end_indices = np.zeros(num_sweeps, dtype=int)
    
    current_index = 0
    for i, sweep in enumerate(sweep_groups):
        sweep_data = dtree[sweep].to_dataset()
        num_rays = sweep_data.dims.get('time', 0)
        
        start_indices[i] = current_index
        end_indices[i] = current_index + num_rays - 1
        current_index += num_rays
    
    # Create DataArrays for the indices
    sweep_start = xr.DataArray(
        data=start_indices,
        dims=("sweep",),
        attrs={"long_name": "Index of first ray in sweep", "units": "count"}
    )
    
    sweep_end = xr.DataArray(
        data=end_indices,
        dims=("sweep",),
        attrs={"long_name": "Index of last ray in sweep", "units": "count"}
    )
    
    # Update or create the dataset
    result = xr.Dataset({
        "sweep_start_ray_index": sweep_start,
        "sweep_end_ray_index": sweep_end
    })
    
    if dataset is not None:
        result = dataset.update(result)
    
    return result


def to_cfradial1(dtree=None, filename=None, calibs=True):
    """
    Convert a radar xarray.DataTree to the CFRadial1 format
    and save it to a file. Ensure that the resulting dataset
    is well-formed and does not include specified extraneous variables.

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarary.DataTree object.
    filename: str, optional
        The name of the output netCDF file.
    calibs: Bool, optional
        Whether to include calibration parameters.
    """
    # Generate the initial ds_cf using the existing mapping functions
    dataset = _variable_mapper(dtree)

    # Handle calibration parameters
    if calibs:
        if "radar_calibration" in dtree:
            calib_params = dtree["radar_calibration"].to_dataset()
            calibs = _calib_mapper(calib_params)
            dataset.update(calibs)

    # Add additional parameters if they exist in dtree
    if "radar_parameters" in dtree:
        radar_params = dtree["radar_parameters"].to_dataset().reset_coords()
        dataset.update(radar_params)

    if "georeferencing_correction" in dtree:
        radar_georef = dtree["georeferencing_correction"].to_dataset().reset_coords()
        dataset.update(radar_georef)

    # Ensure that the data type of sweep_mode and similar variables matches
    if "sweep_mode" in dataset.variables:
        dataset["sweep_mode"] = dataset["sweep_mode"].astype("S")

    # Update global attributes
    dataset.attrs = dtree.attrs
    dataset.attrs["Conventions"] = "Cf/Radial"
    dataset.attrs["version"] = "1.2"
    xradar_version = version("xradar")
    dataset.attrs["history"] += f": xradar v{xradar_version} CfRadial1 export"

    if filename is None:
        time = str(dataset.time[0].dt.strftime("%Y%m%d_%H%M%S").values)
        filename = f"cfrad1_{dataset.instrument_name}_{time}.nc"

    dataset.to_netcdf(filename, format="netcdf4")
