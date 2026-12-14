"""Spatial PRF Functions"""

# Third-party
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline

from .docstrings import add_docstring
from .prf import PRF
from .utils import interpfunc


class SpatialPRF(PRF):
    """Special case where the PRF is a function of focal plane position."""

    @add_docstring(
        parameters=[
            "focal_row",
            "focal_column",
            "flux",
            "pixel_size",
            "sub_pixel_size",
            "scale",
            "imshape",
            "imcorner",
        ]
    )
    def __init__(
        self,
        focal_row,
        focal_column,
        flux,
        pixel_size,
        sub_pixel_size,
        scale=1,
        imshape=(2048, 2048),
        imcorner=(0, 0),
    ):
        """
        Special PRF class for making Pixel Response Functions that change as a function of focal plane position.
        """
        if not flux.ndim == 4:
            raise ValueError("`flux` must be 4D.")
        if not focal_row.shape[0] == flux.shape[2]:
            raise ValueError(
                "`flux` does not have the same input dimension as `row`."
            )
        if not focal_column.shape[0] == flux.shape[3]:
            raise ValueError(
                "`flux` does not have the same input dimension as `column`."
            )
        super().__init__(
            flux=flux,
            pixel_size=pixel_size,
            sub_pixel_size=sub_pixel_size,
            scale=scale,
            imshape=imshape,
            imcorner=imcorner,
        )
        self.focal_row = u.Quantity(focal_row)
        self.focal_column = u.Quantity(focal_column)
        return

    @add_docstring(parameters=["location"])
    def _make_spline(self, location=None):
        """
        Hidden function to create the spline function for interpolating the PRF.
        """
        if location is None:
            location = self._default_location
        flux = interpfunc(
            location[1],
            self.focal_column.value,
            interpfunc(location[0], self.focal_row.value, self.flux),
        )
        self.spline = RectBivariateSpline(
            self.row.to(u.pixel).value.astype(float),
            self.column.to(u.pixel).value.astype(float),
            flux,
        )

    def __repr__(self):
        return "SpatialPRF"

    @add_docstring(parameters=["location"])
    def to_PRF(self, location=None):
        """
        Converts a spatial PRF into a PRF evaluated at a single location, making it faster to compute multiple PRFs, if necessary.
        """
        if location is None:
            location = self._default_location
        self._make_spline(location=location)
        return PRF(
            flux=self.spline(self.row, self.column),
            pixel_size=self.pixel_size,
            sub_pixel_size=self.sub_pixel_size,
            imshape=self.imshape,
            imcorner=(
                int(location[0] - self.imshape[0] / 2),
                int(location[1] - self.imshape[1] / 2),
            ),
        )

    @classmethod
    @add_docstring(parameters=["file"])
    def from_file(cls, file):
        """
        Load a PRF object from a file.
        """
        if isinstance(file, fits.HDUList):
            hdulist = file
        else:
            hdulist = fits.open(file)
        if not len(hdulist) == 4:
            raise ValueError("Expected 4 HDUList extensions in PRF fits file.")
        flux = hdulist[1].data.transpose([2, 3, 0, 1])
        focal_row = hdulist[2].data[:, 0]
        focal_column = hdulist[3].data[0]
        pixel_size = hdulist[0].header["PIXSIZE"] * u.micron / u.pix
        sub_pixel_size = hdulist[0].header["SUBPIXSZ"] * u.micron / u.pix
        imshape = (hdulist[0].header["IMSIZE0"], hdulist[0].header["IMSIZE1"])
        imcorner = (
            hdulist[0].header["IMCRNR0"],
            hdulist[0].header["IMCRNR1"],
        )
        return cls(
            focal_row=u.Quantity(focal_row, "pixel"),
            focal_column=u.Quantity(focal_column, "pixel"),
            flux=flux,
            pixel_size=pixel_size,
            sub_pixel_size=sub_pixel_size,
            imshape=imshape,
            imcorner=imcorner,
        )

    def plot(self, **kwargs):
        """Plots the PRF. Use this functon to visually inspect the PRF."""
        fig, ax = plt.subplots(
            self.flux.shape[2],
            self.flux.shape[3],
            figsize=(10, 10),
            sharex=True,
            sharey=True,
        )
        ax = np.atleast_2d(ax)
        cmap = kwargs.pop("cmap", "viridis")
        vmin = kwargs.pop("vmin", 0)
        vmax = kwargs.pop("vmax", 0.01)
        plt.subplots_adjust(hspace=0, wspace=0)
        for idx in np.arange(0, self.flux.shape[2]):
            for jdx in np.arange(0, self.flux.shape[3]):
                ax[self.flux.shape[2] - idx - 1, jdx].pcolormesh(
                    self.column.value,
                    self.row.value,
                    self.flux[:, :, idx, jdx],
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                )
                ax[self.flux.shape[2] - idx - 1, 0].set(
                    ylabel=int(self.focal_row[idx].value)
                )
                ax[self.flux.shape[2] - 1, jdx].set(
                    xlabel=int(self.focal_column[jdx].value)
                )
        return fig
