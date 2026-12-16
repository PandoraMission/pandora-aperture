"""Thermal PRF Functions"""

# Third-party
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline

from . import NIRDAReference, VISDAReference
from .docstrings import add_docstring
from .prf import PRF
from .utils import interpfunc


class ThermalPRF(PRF):
    """Special case where the PRF is a function of temperature."""

    @add_docstring(
        parameters=[
            "temperature",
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
        temperature,
        flux,
        pixel_size,
        sub_pixel_size,
        scale=1,
        imshape=(2048, 2048),
        imcorner=(0, 0),
    ):
        """
        Temperature PRF class for making Pixel Response Functions that change as a function of focal plane position.
        """
        if not flux.ndim == 3:
            raise ValueError("`flux` must be 3D.")
        if not temperature.shape[0] == flux.shape[2]:
            raise ValueError(
                "`flux` does not have the same input dimension as `temperature`."
            )
        super().__init__(
            flux=flux,
            pixel_size=pixel_size,
            sub_pixel_size=sub_pixel_size,
            scale=scale,
            imshape=imshape,
            imcorner=imcorner,
        )
        self.temperature = u.Quantity(temperature)
        self._default_temperature = 2.4

    @add_docstring(parameters=["temperature"])
    def _make_spline(self, temperature=None):
        """
        Hidden function to create the spline function for interpolating the PRF.
        """
        flux = interpfunc(
            temperature,
            self.temperature.value,
            self.flux,
        )
        self.spline = RectBivariateSpline(
            self.row.to(u.pixel).value.astype(float),
            self.column.to(u.pixel).value.astype(float),
            flux,
        )

    def __repr__(self):
        return "ThermalPRF"

    @add_docstring(parameters=["location"])
    def to_PRF(self, temperature=None):
        """
        Converts a spatial PRF into a PRF evaluated at a single location, making it faster to compute multiple PRFs, if necessary.
        """
        if temperature is None:
            temperature = self._default_temperature
        self._make_spline(temperature=temperature)
        return PRF(
            flux=self.spline(self.row, self.column),
            pixel_size=self.pixel_size,
            sub_pixel_size=self.sub_pixel_size,
            imshape=self.imshape,
            imcorner=self.imcorner,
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
        if not len(hdulist) == 3:
            raise ValueError("Expected 3 HDUList extensions in PRF fits file.")
        flux = hdulist[1].data.transpose([1, 2, 0])
        temperature = hdulist["TEMPERATURE"].data
        pixel_size = hdulist[0].header["PIXSIZE"] * u.micron / u.pix
        sub_pixel_size = hdulist[0].header["SUBPIXSZ"] * u.micron / u.pix
        imshape = (hdulist[0].header["IMSIZE0"], hdulist[0].header["IMSIZE1"])
        imcorner = (
            hdulist[0].header["IMCRNR0"],
            hdulist[0].header["IMCRNR1"],
        )
        return cls(
            temperature=u.Quantity(
                temperature, hdulist["TEMPERATURE"].header["UNIT"]
            ),
            flux=flux,
            pixel_size=pixel_size,
            sub_pixel_size=sub_pixel_size,
            imshape=imshape,
            imcorner=imcorner,
        )

    def evaluate(
        self, location=None, temperature=None, normalize=True, gradients=False
    ):
        """
        Evaluate the PRF model for a target at a given location on the detector.
        """
        if temperature is None:
            temperature = self._default_temperature
        self._make_spline(temperature=temperature)
        return self._evaluate(
            spline=self.spline,
            location=(1024, 1024),
            normalize=normalize,
            gradients=gradients,
        )

    @classmethod
    @add_docstring(parameters=["file"])
    def from_reference(cls, name: str = "visda"):
        """
        Load a PRF from `pandoraref`.
        """
        if name.lower() in ["v", "vis", "vda", "visda"]:
            file = VISDAReference.prf_temperature_file
        elif name.lower() in ["n", "nir", "nirda"]:
            file = NIRDAReference.prf_temperature_file
        else:
            raise ValueError(
                f"Can not parse PRF name '{name}', please select a different name."
            )
        return cls.from_file(file)

    def plot(self, **kwargs):
        """Plots the PRF. Use this functon to visually inspect the PRF."""
        fig, ax = plt.subplots(
            1,
            self.flux.shape[2],
            figsize=(
                self.temperature.shape[0],
                int(np.ceil(((self.flux.shape[0] / self.flux.shape[1]) / 2))),
            ),
            dpi=150,
            # sharex=True,
            # sharey=True,
        )
        ax = np.atleast_2d(ax)
        cmap = kwargs.pop("cmap", "viridis")
        vmin = kwargs.pop("vmin", 0)
        vmax = kwargs.pop("vmax", 0.02)
        plt.subplots_adjust(hspace=0, wspace=0)
        for idx in np.arange(0, self.flux.shape[2]):
            ax[0, self.flux.shape[2] - idx - 1].pcolormesh(
                self.column.value,
                self.row.value,
                self.flux[:, :, idx],
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
            ax[0, self.flux.shape[2] - idx - 1].set(
                xlabel=self.temperature[idx], xticks=[], yticks=[]
            )

            # ax[self.flux.shape[2] - 1,].set(
            #     xlabel=int(self.focal_column.value)
            # )
        return fig
