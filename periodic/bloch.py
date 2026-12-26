"""Primitive-cell Fourier fields with Bloch phases and the Coulomb kernel in Ry."""
import numpy as np


class FourierGrid:
    """Full complex Bloch fields and their periodic spectra on a serial or distributed mesh."""
    def __init__(self, mesh, lattice, cutoff, q, *, domain=None):
        self.mesh = tuple(mesh)
        axes = [np.rint(np.fft.fftfreq(n)*n) for n in mesh]
        whole = (slice(None),)*3
        rs = whole if domain is None else domain.real_slice
        gs = whole if domain is None else domain.reciprocal_slice
        self.domain = domain
        miller = np.stack(np.meshgrid(*(x[s] for x, s in zip(axes, gs)), indexing="ij"), axis=-1)
        recip = 2*np.pi*np.linalg.inv(lattice).T
        self.g = (miller + q) @ recip
        self.g2 = np.einsum("...i,...i->...", self.g, self.g)
        self.keep = self.g2 <= cutoff
        # A retained mode on the edge can alias its conjugate onto a different G.
        # Enumerate the two omitted faces bordering each axis (also for skew cells).
        for a in range(3):
            bounds = [np.arange(x.min()-1, x.max()+2) for x in axes]
            bounds[a] = [axes[a].min()-1, axes[a].max()+1]
            face = (np.stack(np.meshgrid(*bounds, indexing="ij"), axis=-1) + q) @ recip
            if np.any(np.sum(face**2, axis=-1) <= cutoff):
                raise ValueError("Enlarge the SCF charge mesh to resolve the shifted |G+q| cutoff")
        self.kernel = np.zeros_like(self.g2)
        nonzero = self.keep & (self.g2 > 1e-20)
        self.kernel[nonzero] = 8*np.pi/self.g2[nonzero]
        frac = np.stack(np.meshgrid(*(np.arange(n)[s]/n for n, s in zip(mesh, rs)), indexing="ij"), axis=-1)
        self.phase = np.exp(2j*np.pi*(frac @ q))

    def spectrum(self, field):
        """Remove the Bloch phase and transform a scalar or Cartesian vector field."""
        phase = self.phase if field.ndim == 3 else self.phase[..., None]
        periodic = field * phase.conj()
        if self.domain is not None:
            return self.domain.fftn(periodic)
        return np.fft.fftn(periodic, axes=(0, 1, 2))

    def field(self, spectrum):
        phase = self.phase if spectrum.ndim == 3 else self.phase[..., None]
        if self.domain is not None:
            return phase*self.domain.ifftn(spectrum)
        return phase*np.fft.ifftn(spectrum, axes=(0, 1, 2))

    def hartree(self, density):
        return self.field(self.kernel*self.spectrum(density.reshape(self.phase.shape))).ravel()
