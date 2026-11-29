"""Clean-room spectral-gate residual adapters for the U2 encoder bottleneck.

Attribution
-----------
The gate follows the shared frequency-domain primitive audited in the pinned
FSE-Mamba release (used there inside MSFPM, DSEA and FDGA); see the project
research notes ``FSE_RESEARCH.md`` sections 6.0 and 10.  The upstream release
carries no license, so this is a clean-room reimplementation rather than a
copy of upstream code.  It is not presented as reproducing FSE-Mamba or
FDPR-DBNet: one primitive is isolated and re-housed as an opt-in residual
adapter at a different width and placement.

Source semantics
----------------
* The gate is real valued, derived from the real part of the full 2-D FFT,
  and multiplies the full complex spectrum before the inverse transform.
* ``fft`` collapses the filtered complex field with ``abs`` (magnitudes only),
  as the audited source does.
* The two 1x1 convolutions keep their biases, as in the audited source
  (the gate is ``sigmoid(conv1x1(ReLU(BN(conv1x1(.)))))``).

Documented corrections (deviations from the audited source)
-----------------------------------------------------------
* Reduction floor ``r = max(4, channels // 16)``: the source's ``d // 16``
  yields zero channels for narrow widths, which is unconstructible.
* ``nn.ReLU()`` used correctly; the source passes an int as the ``inplace``
  argument (``nn.ReLU(input_dim)``).
* A zero-initialized scalar residual gate wraps every variant, so the module
  is exactly the identity at initialization.
* Computation is forced to float32 and the result is cast back to the input
  dtype, independent of any surrounding autocast context.

Variants (one serialized key ``spectral_gate``)
-----------------------------------------------
* ``fft``: ``y = abs(ifft2(sigmoid(W(Re(fft2(x)))) * fft2(x)))``.
* ``gap``: parameter-matched control; ``gate = sigmoid(W(GAP(x)))`` squashed
  to a channel gate, ``y = x * gate`` (no Fourier transform).  Precise
  contrast (ticket 53 fix 7): ``gap``
  does not isolate the Fourier transform alone.
  Besides removing the FFT it changes the gate-input granularity
  (a channel-constant GAP descriptor instead of the per-pixel
  ``Re(fft2(.))`` map) and the BatchNorm normalization scope: the gate BN
  sees ``(B, r, 1, 1)`` -- only ``B`` values per channel, falling back to
  frozen running statistics at batch 1 -- versus ``(B, r, H, W)`` for
  ``fft``/``phase``.  The fft-vs-gap contrast therefore bundles transform,
  gate granularity and normalization shape; only ``fft`` vs ``phase``
  isolates a single choice (magnitude ``abs`` vs real-part readout).
* ``phase``: identical to ``fft`` except ``y = Re(ifft2(...))`` instead of
  ``abs`` (the phase-collapse ablation).

Every variant returns ``out = x + gamma * y`` with scalar ``gamma``
initialized to zero.
"""

import torch
import torch.nn as nn

SPECTRAL_GATE_TYPES = ('none', 'fft', 'gap', 'phase')
_ACTIVE_VARIANTS = SPECTRAL_GATE_TYPES[1:]


def _conv1x1(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)


class SpectralGate(nn.Module):
    """Zero-initialized residual spectral gate (``fft``/``gap``/``phase``)."""

    def __init__(self, channels, variant='fft'):
        super(SpectralGate, self).__init__()
        if variant not in _ACTIVE_VARIANTS:
            raise ValueError('spectral gate variant must be one of {}, got {!r}'.format(
                _ACTIVE_VARIANTS, variant))
        channels = int(channels)
        if channels <= 0:
            raise ValueError('spectral gate channels must be positive, got {!r}'.format(channels))

        self.channels = channels
        self.variant = variant
        self.reduction = max(4, channels // 16)
        self.gate = nn.Sequential(
            _conv1x1(channels, self.reduction),
            nn.BatchNorm2d(self.reduction),
            nn.ReLU(),
            _conv1x1(self.reduction, channels),
        )
        self.gamma = nn.Parameter(torch.zeros(()))

    def _gate_map(self, fmap):
        conv_in, bn, activation, conv_out = self.gate
        out = conv_in(fmap)
        if self.training and out.shape[0] * out.shape[2] * out.shape[3] <= 1:
            # torch's training-mode BatchNorm requires more than one value per
            # channel.  A batch-1 gate descriptor (the GAP control at batch 1)
            # has exactly one; use the running statistics there instead of
            # raising, without touching the running-stat updates.
            out = torch.nn.functional.batch_norm(
                out, bn.running_mean, bn.running_var, bn.weight, bn.bias,
                training=False, momentum=0.0, eps=bn.eps)
        else:
            out = bn(out)
        out = activation(out)
        return torch.sigmoid(conv_out(out))

    def forward(self, x):
        input_dtype = x.dtype
        x32 = x.float()

        if self.variant == 'gap':
            gate = self._gate_map(x32.mean(dim=(-2, -1), keepdim=True))
            y = x32 * gate
        else:
            spectrum = torch.fft.fft2(x32)
            gate = self._gate_map(spectrum.real)
            filtered = torch.fft.ifft2(gate * spectrum)
            if self.variant == 'fft':
                y = filtered.abs()
            else:
                y = filtered.real

        y = y.to(dtype=input_dtype)
        gamma = self.gamma.to(dtype=input_dtype)
        return x + gamma * y
