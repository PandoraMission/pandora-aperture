"""Dispersed PRF Functions"""

# Third-party
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline
from sparse3d import Sparse3D

from . import NIRDAReference
from .docstrings import add_docstring
from .prf import PRF
from .utils import interpfunc


class DispersedPRF(PRF):
    """Special case where PRF is dispersed in a line"""

    @add_docstring(
        parameters=[
            "trace_row",
            "trace_column",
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
        trace_row,
        trace_column,
        flux,
        pixel_size,
        sub_pixel_size,
        scale=1,
        norm=1,
        imshape=(400, 80),
        imcorner=(0, 0),
    ):
        """
        Special PRF class for making Pixel Response Functions that is dispersed across pixels.
        """
        if not flux.ndim == 3:
            raise ValueError("`flux` must be 3D.")
        if not trace_row.shape[0] == flux.shape[0]:
            raise ValueError(
                "`flux` does not have the same input dimension as `trace_row`."
            )
        if not trace_column.shape[0] == flux.shape[0]:
            raise ValueError(
                "`flux` does not have the same input dimension as `trace_column`."
            )
        super().__init__(
            flux=flux,
            pixel_size=pixel_size,
            sub_pixel_size=sub_pixel_size,
            scale=scale,
            imshape=imshape,
            imcorner=imcorner,
        )
        self.norm = norm
        self.trace_column = u.Quantity(trace_column, "pixel")
        self.trace_row = u.Quantity(trace_row, "pixel")

    @property
    def shape(self):
        return self.flux.shape[1:]

    def __len__(self):
        return self.flux.shape[0]

    def __repr__(self):
        return f"DispersedPRF [{len(self)} elements]"

    @add_docstring(parameters=["location"])
    def _make_spline(self, location=None):
        """
        Hidden function to create the spline function for interpolating the PRF.
        """
        if self.spline is None:
            self.spline = [
                RectBivariateSpline(
                    self.column.to(u.pixel).value.astype(float),
                    self.row.to(u.pixel).value.astype(float),
                    self.flux[idx],
                )
                for idx in range(len(self))
            ]

    @add_docstring(
        parameters=["location", "normalize", "gradients"],
        returns=["row_im", "column_im", "prf_im", "dprf_im"],
    )
    def evaluate(self, location=None, normalize=True, gradients=False):
        if location is None:
            location = self._default_location
        self._make_spline(location=location)
        rs, cs, prf_ims = [], [], []
        if gradients:
            dprf_ims = []
        for idx in range(len(self)):
            if gradients:
                r, c, prf_im, dprf_im = self._evaluate(
                    spline=self.spline[idx],
                    location=(
                        location[0] + self.trace_row[idx].value,
                        location[1] + self.trace_column[idx].value,
                    ),
                    normalize=normalize,
                    gradients=gradients,
                )
            else:
                r, c, prf_im = self._evaluate(
                    spline=self.spline[idx],
                    location=(
                        location[0] + self.trace_row[idx].value,
                        location[1] + self.trace_column[idx].value,
                    ),
                    normalize=normalize,
                    gradients=gradients,
                )
            if normalize:
                prf_im *= self.norm
                if gradients:
                    dprf_im *= self.norm
            rs.append(r)
            cs.append(c)
            prf_ims.append(prf_im)
            if gradients:
                dprf_ims.append(dprf_im)
        rs, cs = np.asarray(rs), np.asarray(cs)
        rs = rs[:, :, None] * np.ones((cs.shape[0], 1, cs.shape[1]), int)
        cs = cs[:, None, :] * np.ones((rs.shape[0], rs.shape[1], 1), int)
        if gradients:
            return (
                rs,
                cs,
                np.asarray(prf_ims),
                np.asarray(dprf_ims).transpose([1, 0, 2, 3]),
            )
        return rs, cs, np.asarray(prf_ims)

    @add_docstring(
        parameters=["location", "normalize", "gradients"],
        returns=["X", "dX0", "dX1"],
    )
    def to_sparse3d(
        self,
        location=None,
        normalize=True,
        gradients=False,
    ):
        if gradients:
            r, c, prf_im, dprf_im = self.evaluate(
                location=location, normalize=normalize, gradients=gradients
            )
            dX0 = Sparse3D(
                data=dprf_im[0].transpose([1, 2, 0]),
                row=r.transpose([1, 2, 0]),
                col=c.transpose([1, 2, 0]),
                imshape=self.imshape,
                imcorner=self.imcorner,
            )
            dX1 = Sparse3D(
                data=dprf_im[1].transpose([1, 2, 0]),
                row=r.transpose([1, 2, 0]),
                col=c.transpose([1, 2, 0]),
                imshape=self.imshape,
                imcorner=self.imcorner,
            )
            X = Sparse3D(
                data=prf_im.transpose([1, 2, 0]),
                row=r.transpose([1, 2, 0]),
                col=c.transpose([1, 2, 0]),
                imshape=self.imshape,
                imcorner=self.imcorner,
            )
            return X, dX0, dX1
        else:
            r, c, prf_im = self.evaluate(
                location=location, normalize=normalize
            )
            X = Sparse3D(
                data=prf_im.transpose([1, 2, 0]),
                row=r.transpose([1, 2, 0]),
                col=c.transpose([1, 2, 0]),
                imshape=self.imshape,
                imcorner=self.imcorner,
            )
            return X

    @classmethod
    @add_docstring(parameters=["file", "pixel_resolution"])
    def from_file(cls, file, pixel_resolution=0.25):
        """
        Load a PRF object from a file.
        """
        if isinstance(file, fits.HDUList):
            hdulist = file
        else:
            hdulist = fits.open(file)
        # if not len(hdulist) == 4:
        #     raise ValueError("Expected 4 HDUList extensions in PRF fits file.")
        flux = hdulist[1].data
        trace_column = u.Quantity(hdulist[2].data, "pixel")
        trace_row = u.Quantity(hdulist[3].data, "pixel")

        def _interpolate_prf(x, y, flux, pixel_resolution):
            y2 = np.arange(
                np.floor(y.value.min()),
                np.ceil(y.value.max()),
                pixel_resolution,
            )
            x2 = np.interp(y2, y.value, x.value)
            flux2 = np.asarray(
                [
                    interpfunc(yi, y.value, flux.transpose([1, 2, 0]))
                    for yi in y2
                ]
            )
            return x2 * u.pixel, y2 * u.pixel, flux2

        trace_column, trace_row, flux = _interpolate_prf(
            trace_column, trace_row, flux, pixel_resolution=pixel_resolution
        )

        pixel_size = hdulist[0].header["PIXSIZE"] * u.micron / u.pix
        sub_pixel_size = hdulist[0].header["SUBPIXSZ"] * u.micron / u.pix
        # This should come from the file...
        imshape = (hdulist[0].header["IMSIZE0"], hdulist[0].header["IMSIZE1"])
        imcorner = (
            hdulist[0].header["IMCRNR0"],
            hdulist[0].header["IMCRNR1"],
        )
        norm = hdulist[0].header["NORM"]
        return cls(
            trace_row=trace_row,
            trace_column=trace_column,
            flux=flux,
            pixel_size=pixel_size,
            sub_pixel_size=sub_pixel_size,
            norm=norm,
            imshape=imshape,
            imcorner=imcorner,
        )

    @classmethod
    @add_docstring(parameters=["name", "pixel_resolution"])
    def from_reference(cls, name: str = "nirda", pixel_resolution=0.25):
        """
        Load a PRF from `pandoraref`.
        """
        if name.lower() in ["v", "vis", "vda", "visda"]:
            raise ValueError(
                f"Can not open VISDA PRF with class `{cls.__name__}`. Try a `PRF` or `SpatialPRF`."
            )
        elif name.lower() in ["n", "nir", "nirda", "ir"]:
            file = NIRDAReference.prf_file
        else:
            raise ValueError(
                f"Can not parse PRF name '{name}', please select a different name."
            )
        return cls.from_file(file, pixel_resolution=pixel_resolution)

    def plot(self, **kwargs):
        """Plots the PRF. Use this functon to visually inspect the PRF."""
        X = self.to_sparse3d(
            (
                self.imcorner[0] + self.imshape[0] / 2,
                self.imcorner[1] + self.imshape[1] / 2,
            )
        )
        fig, ax = plt.subplots(
            figsize=(7, 7),
            dpi=kwargs.pop("dpi", 100),
        )
        cmap = kwargs.pop("cmap", "viridis")
        vmin = kwargs.pop("vmin", 0)
        vmax = kwargs.pop("vmax", 0.1)
        im = ax.pcolormesh(
            X.dot(np.ones(len(X))),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set(
            xlabel="Pixel Column",
            ylabel="Pixel Row",
            title="PRF",
            aspect="equal",
        )
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("PRF")
        return fig
