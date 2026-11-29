"""MSFPM-lite: multi-scale dilated + magnitude-gated spectral block.

Attribution
-----------
Derived from the MSFPM bottleneck module (``Module2``) audited in the pinned
FSE-Mamba release; see ``FSE_RESEARCH.md`` sections 6.2, 7 and 8.  The upstream
release carries no license, so this is a clean-room reimplementation of the
audited equations, not a copy of upstream code.  It is not presented as
reproducing FSE-Mamba: one bottleneck mechanism is isolated and re-housed as an
opt-in residual adapter at the local W-Net U2 bottleneck (32 channels at the
retained reference).  Label: "MSFPM-lite, corrected/interpreted" - upstream's
"multi-scale" is a cascade of dilated 3x3 convolutions (their issue #2) and its
768-channel module is dead code in the released network.

Audited source semantics (MSFPM)
--------------------------------
* Four 3x3 dilated branches with dilations 1, 3, 5, 7 at the same resolution.
  Upstream cascades the scales and shares one spectral gate; this block runs
  them in parallel with one gate per branch (the ticket's "per-branch gate").
* Each branch ``t_k = Conv3x3_dk(x)``; a gated spectral residual is added.
* The shared frequency-domain primitive ("spectral gate", ``FSE_RESEARCH``
  section 6.0) is used unchanged in form, matching
  ``models/spectral_gate.py``:

      S_k = FFT2(t_k)
      g_k = sigmoid( Conv1x1_{d->r}(Re(S_k)) -> BN -> ReLU -> Conv1x1_{r->d} )
      y_k = |IFFT2(g_k * S_k)|                     # magnitude only, phase dropped
      b_k = t_k + y_k

  with ``r = max(4, d // 16)``.  The upstream ``d // 16`` is zero at narrow
  widths (unconstructible), so the project floor is retained.  Upstream wraps
  the collapsed magnitudes in ``ReLU(BN(.))``; the project's audited
  implementation collapses magnitudes only, and this block follows that
  implementation so the two adapters remain directly comparable.
* ``plain`` is the ordinary-convolution control: the four
  dilated branches and the reduce/out path are unchanged, the Fourier
  transform and magnitude collapse are removed, and an identical-parameter
  spatial gate is applied:

      g_k = sigmoid( Conv1x1_{d->r}(t_k) -> BN -> ReLU -> Conv1x1_{r->d} )
      b_k = t_k + g_k * t_k

  ``fft`` and ``plain`` therefore have exactly the same parameter count
  (21,105 at d = 32) and the gate MLPs see BatchNorm inputs of identical
  shape, so the contrast isolates the FFT/magnitude readout from an
  equal-budget ordinary gated convolution.
* ``cat([x, b_1, b_2, b_3, b_4]) -> Conv1x1(5d -> d) -> Conv3x3(d -> d)``,
  then the zero-initialized scalar residual ``out = x + gamma * y``.  ``gamma``
  starts at exactly zero, so the module is the identity at initialization.
  Upstream's out path is ``3x3 d -> d/2`` followed by ``1x1 d/2 -> d``; the
  ticket specifies a single out convolution, so this block uses ``3x3 d -> d``
  (which also helps keep the slim module inside the 25k budget).
* Computation is forced to float32 and the result is cast back to the input
  dtype, independent of any surrounding autocast context.

Parameter budget (d = 32)
-------------------------
The audited full-width layout (four dense 3x3 ``d -> d`` branches) costs
52,593 parameters for either variant, over the ticket's 25,000 budget:

    branches  4 * (9 d^2 + d)   = 36,992
    gates     4 * (2 d r + 3r + d) = 1,200
    reduce    5 d^2 + d         =  5,152
    out       9 d^2 + d         =  9,248
    gamma                       =      1

The implemented slim layout uses a depthwise dilated 3x3 plus a 1x1 pointwise
convolution per branch and costs 21,105 parameters for both ``fft`` and
``plain``:

    branches  4 * (d^2 + 11 d)  =  5,504
    gates     4 * (2 d r + 3r + d) = 1,200
    reduce    5 d^2 + d         =  5,152
    out       9 d^2 + d         =  9,248
    gamma                       =      1

At d = 64 (``big_wnet``'s U2 bottleneck) the slim layout costs 79,025, so the
model-factory validator restricts this key to the 32-channel ``wnet`` seam.
"""

import torch
import torch.nn as nn

MSFPM_LITE_TYPES = ('none', 'fft', 'plain')
_ACTIVE_VARIANTS = MSFPM_LITE_TYPES[1:]
_DILATIONS = (1, 3, 5, 7)


class _GateMLP(nn.Module):
    """Audited channel-gate MLP: ``sigmoid(conv1x1(ReLU(BN(conv1x1(.)))))``."""

    def __init__(self, channels):
        super(_GateMLP, self).__init__()
        self.reduction = max(4, channels // 16)
        self.conv_in = nn.Conv2d(channels, self.reduction, kernel_size=1, bias=True)
        self.bn = nn.BatchNorm2d(self.reduction)
        self.activation = nn.ReLU()
        self.conv_out = nn.Conv2d(self.reduction, channels, kernel_size=1, bias=True)

    def forward(self, fmap):
        out = self.conv_in(fmap)
        if self.training and out.shape[0] * out.shape[2] * out.shape[3] <= 1:
            # Training-mode BatchNorm needs more than one value per channel.
            # A batch-1 descriptor of a 1x1 map has exactly one; use the
            # running statistics there instead of raising.
            out = torch.nn.functional.batch_norm(
                out, self.bn.running_mean, self.bn.running_var,
                self.bn.weight, self.bn.bias,
                training=False, momentum=0.0, eps=self.bn.eps)
        else:
            out = self.bn(out)
        return torch.sigmoid(self.conv_out(self.activation(out)))


class MSFPMLite(nn.Module):
    """Zero-initialized multi-scale dilated spectral block (``fft``/``plain``)."""

    def __init__(self, channels, variant='fft'):
        super(MSFPMLite, self).__init__()
        if variant not in _ACTIVE_VARIANTS:
            raise ValueError('msfpm_lite variant must be one of {}, got {!r}'.format(
                _ACTIVE_VARIANTS, variant))
        channels = int(channels)
        if channels <= 0:
            raise ValueError('msfpm_lite channels must be positive, got {!r}'.format(channels))

        self.channels = channels
        self.variant = variant
        self.dilations = _DILATIONS

        # Slim branches: depthwise dilated 3x3 + 1x1 pointwise.  Dense 3x3
        # branches would exceed the 25k module budget at 32 channels.
        self.branches = nn.ModuleList()
        for dilation in _DILATIONS:
            self.branches.append(nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3,
                          padding=dilation, dilation=dilation,
                          groups=channels, bias=True),
                nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            ))

        self.gates = nn.ModuleList([_GateMLP(channels) for _ in _DILATIONS])
        self.reduce = nn.Conv2d(5 * channels, channels, kernel_size=1, bias=True)
        self.out = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _spectral_residual(fmap, gate):
        spectrum = torch.fft.fft2(fmap)
        gate_map = gate(spectrum.real)
        return torch.fft.ifft2(gate_map * spectrum).abs()

    def forward(self, x):
        input_dtype = x.dtype
        x32 = x.float()

        parts = [x32]
        for branch, gate in zip(self.branches, self.gates):
            t = branch(x32)
            if self.variant == 'fft':
                parts.append(t + self._spectral_residual(t, gate))
            else:
                parts.append(t + gate(t) * t)

        y = self.out(self.reduce(torch.cat(parts, dim=1)))
        y = y.to(dtype=input_dtype)
        gamma = self.gamma.to(dtype=input_dtype)
        return x + gamma * y
