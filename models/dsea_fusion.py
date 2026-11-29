"""DSEA-derived, iAFF-family cross-gated two-input fusion at the U1->U2 bridge.

Attribution and naming
----------------------
The fusion algebra follows the two-input DSEA module audited in the pinned
FSE-Mamba release (``DSEA.py`` ``Module3``; research note ``FSE_RESEARCH.md``
sections 6.3 and 10, candidate A).  That algebra -- complementary sigmoid
cross-gates with residual bases on the two inputs and a sequential update --
belongs to the iAFF (WACV 2021) / FAMNet (AAAI 2025) family, so this module is
labeled exactly that: a **DSEA-derived / iAFF-family cross-gated fusion,
corrected**.  The upstream release carries no license and this file is a
clean-room reimplementation, not a reproduction of FSE-Mamba, FDPR-DBNet, or
any other paper.  The contested upstream branding phrase is intentionally not
used.

Documented corrections (deviations from the audited source)
-----------------------------------------------------------
* **Independent branch projections.**  The audited source computes
  ``Los`` and ``Hos`` with the same shared ``conv`` applied twice to the same
  concatenated input, so the two "branches" are bit-identical before the
  branch-specific processing (a documented upstream degeneracy).  This module
  gives each branch its own ``Conv1x1(2C->C)``.
* **Separate cross gates.**  The audited source uses each branch output as its
  own sigmoid gate.  This module computes both gates with 3x3 convolutions on
  the concatenation of the two processed branch features, then applies the
  same sequential update.
* **Zero-initialized residual gate.**  ``out = x + gamma * fused`` with scalar
  ``gamma = 0``, so the module is exactly the identity at initialization.
* **Simplified spectral gate.**  The audited spectral primitive uses a
  bottlenecked 1x1 reduction with a floor hazard (``d // 16`` is zero at
  d=8).  Here the gate is ``sigmoid(BN(conv3x3(Re(fft2(x)))))`` at full width,
  which avoids the reduction entirely.  The source semantics that are kept:
  the gate is real valued, derived from the real part of the full complex
  FFT, multiplies the full complex spectrum, and the filtered field is
  collapsed with ``abs`` (magnitudes only).  The source's post-``abs``
  BN+ReLU is omitted to keep the primitive to the documented simple form.
* Computation is forced to float32 for the FFT branch and cast back to the
  input dtype.  No additional RNG draws are made at forward time.

Exact forward form (``corrected``)
----------------------------------
With ``A = u2_feature`` (the post-A1 U2 decoder feature, the source's ``Hin``)
and ``B = u1_feature`` (the aligned U1 decoder feature, the source's ``Lin``)::

    branch_in = cat[A, B]
    los = proj_low(branch_in)                 # independent Conv1x1(2C->C)
    hos = proj_high(branch_in)                # independent Conv1x1(2C->C)
    L = spatial(los)                          # two Conv3x3(C->C)+BN+ReLU
    spectrum = fft2(hos.float())
    gate = sigmoid(BN(conv3x3(spectrum.real)))          # C-channel gate
    H = abs(ifft2(gate * spectrum))                     # magnitudes only
    g_L = sigmoid(conv3x3(cat[L, H]))         # cross gate, C channels
    g_H = sigmoid(conv3x3(cat[L, H]))         # cross gate, C channels
    L' = B + B*g_L + (1-g_L)*g_H*H            # residual base on the U1 input
    H' = A + A*g_H + (1-g_H)*g_L*L'           # uses the already updated L'
    fused = conv3x3(cat[H', L'])              # C channels
    out = A + gamma * fused                   # gamma scalar, zero at init

The ``plain`` variant keeps the same branch structure and the same three
3x3(2C->C) fusion convolutions, but removes the sigmoid cross gates and the
sequential residual algebra::

    p_L = conv3x3(cat[L, H])                  # plain feature, no sigmoid
    p_H = conv3x3(cat[L, H])                  # plain feature, no sigmoid
    fused = conv3x3(cat[p_H, p_L])

It is therefore exactly parameter-matched to ``corrected``.  The contrast it
supports is precise: **no learned cross gating**.  The ``plain`` variant
retains the spectral branch (``h_branch``, ``self.spectral_gate``) including
its sigmoid gate and removes only the cross gates and the sequential residual
update, so ``corrected``-vs-``plain`` isolates the cross-gating algebra and
does NOT isolate the Fourier/spectral branch.  (An earlier version of this
paragraph misdescribed the contrast; this wording is the corrected claim.)

Reading notes (notation in the implementation brief)
----------------------------------------------------
The ticket brief writes the update as
``L' = Lin + Lin*g_L + (1-g_L)*g_H*H_in`` with ``H_in`` in the collision term.
The audited source uses its spectral branch output (``H_feature``) there while
keeping the original inputs as residual bases; this module follows the audited
algebra, so ``H`` in the formula above is the spectral branch output
(``h_branch``).  The brief's ``Cat(Los,Hos)`` is likewise read as the
concatenation of the two *processed* branch features, because the audited
gates are functions of the branch outputs rather than of the raw projections.
"""

import torch
import torch.nn as nn

DSEA_FUSION_TYPES = ('none', 'corrected', 'plain')
_ACTIVE_VARIANTS = DSEA_FUSION_TYPES[1:]


def _conv3x3(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True)


class DSEAFusion(nn.Module):
    """Corrected two-input cross-gated fusion for the U1->U2 half-scale bridge."""

    def __init__(self, channels, variant='corrected'):
        super(DSEAFusion, self).__init__()
        if variant not in _ACTIVE_VARIANTS:
            raise ValueError('dsea fuse variant must be one of {}, got {!r}'.format(
                _ACTIVE_VARIANTS, variant))
        channels = int(channels)
        if channels <= 0:
            raise ValueError('dsea fusion channels must be positive, got {!r}'.format(channels))

        self.channels = channels
        self.variant = variant

        # Independent branch projections: the upstream shared-conv degeneracy
        # is the documented defect this correction removes.
        self.proj_low = nn.Conv2d(2 * channels, channels, kernel_size=1, bias=True)
        self.proj_high = nn.Conv2d(2 * channels, channels, kernel_size=1, bias=True)

        # Spatial (L) branch: two 3x3 convolutions.
        self.spatial = nn.Sequential(
            _conv3x3(channels, channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            _conv3x3(channels, channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

        # Spectral (H) gate: conv3x3 + BN + sigmoid applied to Re(fft2(x)).
        self.spectral_gate = nn.Sequential(
            _conv3x3(channels, channels),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )

        # Cross gates.  Both consume the concatenation of the processed
        # branch features; in the plain control they are plain feature convs.
        self.cross_low = _conv3x3(2 * channels, channels)
        self.cross_high = _conv3x3(2 * channels, channels)

        # Output projection on cat[H', L'] (corrected) or the plain features.
        self.out = _conv3x3(2 * channels, channels)

        self.gamma = nn.Parameter(torch.zeros(()))

    @staticmethod
    def cross_update(l_in, h_in, h_branch, g_l, g_h):
        """Apply the audited sequential cross-update algebra.

        ``H'`` consumes the already updated ``L'``; this order is the audited
        source order and is deliberately not symmetrized.
        """
        l_new = l_in + l_in * g_l + (1.0 - g_l) * g_h * h_branch
        h_new = h_in + h_in * g_h + (1.0 - g_h) * g_l * l_new
        return l_new, h_new

    def _spectral_filter(self, x):
        input_dtype = x.dtype
        x32 = x.float()
        spectrum = torch.fft.fft2(x32)
        gate = self.spectral_gate(spectrum.real)
        filtered = torch.fft.ifft2(gate * spectrum)
        return filtered.abs().to(dtype=input_dtype)

    def forward(self, u2_feature, u1_feature):
        """Fuse ``u2_feature`` (post-A1) with the aligned ``u1_feature``."""
        if u2_feature.dim() != 4 or u1_feature.dim() != 4:
            raise ValueError('dsea fusion expects 4-D feature maps, got {} and {}'.format(
                tuple(u2_feature.shape), tuple(u1_feature.shape)))
        if u2_feature.shape != u1_feature.shape:
            raise ValueError('dsea fusion inputs must have identical shapes, got {} and {}'.format(
                tuple(u2_feature.shape), tuple(u1_feature.shape)))
        if u2_feature.shape[1] != self.channels:
            raise ValueError('dsea fusion expected {} channels, got {}'.format(
                self.channels, u2_feature.shape[1]))

        branch_input = torch.cat([u2_feature, u1_feature], dim=1)
        los = self.proj_low(branch_input)
        hos = self.proj_high(branch_input)
        l_branch = self.spatial(los)
        h_branch = self._spectral_filter(hos)
        branch_pair = torch.cat([l_branch, h_branch], dim=1)

        if self.variant == 'plain':
            p_low = self.cross_low(branch_pair)
            p_high = self.cross_high(branch_pair)
            fused = self.out(torch.cat([p_high, p_low], dim=1))
        else:
            g_l = torch.sigmoid(self.cross_low(branch_pair))
            g_h = torch.sigmoid(self.cross_high(branch_pair))
            l_new, h_new = self.cross_update(u1_feature, u2_feature, h_branch, g_l, g_h)
            fused = self.out(torch.cat([h_new, l_new], dim=1))

        input_dtype = u2_feature.dtype
        gamma = self.gamma.to(dtype=input_dtype)
        return u2_feature + gamma * fused.to(dtype=input_dtype)
