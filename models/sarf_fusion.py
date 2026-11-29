"""Opt-in SARF-style complementary gated fusion at the U1-to-U2 half-scale bridge.

Label: SARF-style, corrected/interpreted. SARF (Eqs. 9-12) is the only FDPR
module whose published equations are self-consistent, but its reported ablation
gain (+0.53 Dice) was within seed noise, so this module completes the
mechanism matrix rather than chasing an expected gain. The published form is
adapted as follows, and every deviation is deliberate:

    paper beta:  sigma(Conv1x1(GAP(DWConv3x3(Cat(Fhigh, Flow)))))
                 -> a channel-wise descriptor and 1x1 mixing.
    here beta:   sigma(Conv3x3(Cat(high, low)))
                 -> a spatially varying per-pixel/per-channel gate, per the
                 ticket's corrected form.
    paper F^:    Fhigh * beta + Fhigh, Flow * (1 - beta) + Flow
                 -> residual self-addition (amplification), not a partition.
    here fused:  beta * low + (1 - beta) * high
                 -> complementary convex blend; the branch outputs sum to the
                 same total weight, so the gate soft-selects rather than adds.
    paper edge:  M = sigma(Conv7x7(Max_c(F^high))) + sigma(Conv7x7(Mean_c(F^high))),
                 Slow = Conv3x3(F^low * M)
                 -> a channel-reduced spatial map applied multiplicatively.
    here edge:   depthwise 7x7 + pointwise 1x1 residual on the fused feature,
                 added to the blend; a lightweight local-context correction
                 labelled edge guidance, not a reproduction of Eq. 12.

The whole correction is a zero-initialized residual on the U2 decoder feature:

    y = x_u2 + gamma * (fused + edge)

with ``gamma`` (``output_gate``) initialized to exactly 0.0, so an enabled
instance is feature-off-equivalent at initialization. ``low`` is the branch
conv on the U1 decoder feature (the coarse stream) and ``high`` is the branch
conv on the U2 decoder feature (the refinement stream); both are ordinary
3x3 convolutions, as in Eqs. 10-12.

Variants:
    corrected: complementary sigmoid gate beta as above.
    plain: gating control. Same branch convolutions, same edge path, fixed
        0.5 blend and no sigmoid. The removed gate convolution
        (2C -> C, 3x3, 18C^2 + C params) is replaced by an ordinary
        parameter-identical 3x3 convolution (2C -> C) on the same concatenated
        input, added to the blend. At C = 16 both variants have exactly
        10,337 parameters (37C^2 + 54C + 1), so capacity and input access are
        held constant and the contrast isolates the sigmoid gate. Caveat: the
        plain path is purely linear (no sigmoid, ReLU or any other
        nonlinearity anywhere), so a corrected-vs-plain difference conflates
        gating with nonlinearity as such -- an artificially weak control
        unless paired with a nonlinearity-matched one. The additive
        compensation term is a control-grade capacity stand-in, not a plain
        concat fusion.
"""

import torch
import torch.nn as nn

SARF_FUSION_TYPES = ['none', 'corrected', 'plain']


class SarfFusion(nn.Module):
    """SARF-style corrected complementary gated fusion."""

    def __init__(self, channels=16):
        super(SarfFusion, self).__init__()
        self.low_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.high_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.gate = nn.Conv2d(2 * channels, channels, kernel_size=3, padding=1)
        self.edge_depthwise = nn.Conv2d(channels, channels, kernel_size=7,
                                        padding=3, groups=channels)
        self.edge_pointwise = nn.Conv2d(channels, channels, kernel_size=1)
        self.output_gate = nn.Parameter(torch.zeros(()))

    def forward(self, b, a):
        low = self.low_conv(a)
        high = self.high_conv(b)
        beta = torch.sigmoid(self.gate(torch.cat([high, low], dim=1)))
        fused = beta * low + (1.0 - beta) * high
        edge = self.edge_pointwise(self.edge_depthwise(fused))
        return b + self.output_gate * (fused + edge)


class SarfPlainControl(nn.Module):
    """Gating control: fixed 0.5 blend, no gate, no sigmoid.

    ``compensate`` is an ordinary 3x3 convolution with the same shape and
    parameter count as the removed gate convolution. It consumes the same
    concatenated branch input and is added to the fixed blend, so the control
    is parameter- and input-matched without gating -- but purely linear, so
    the contrast conflates gating with nonlinearity (see module docstring).
    """

    def __init__(self, channels=16):
        super(SarfPlainControl, self).__init__()
        self.low_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.high_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.compensate = nn.Conv2d(2 * channels, channels, kernel_size=3,
                                    padding=1)
        self.edge_depthwise = nn.Conv2d(channels, channels, kernel_size=7,
                                        padding=3, groups=channels)
        self.edge_pointwise = nn.Conv2d(channels, channels, kernel_size=1)
        self.output_gate = nn.Parameter(torch.zeros(()))

    def forward(self, b, a):
        low = self.low_conv(a)
        high = self.high_conv(b)
        fused = 0.5 * (low + high) + self.compensate(
            torch.cat([high, low], dim=1))
        edge = self.edge_pointwise(self.edge_depthwise(fused))
        return b + self.output_gate * (fused + edge)


def build_sarf_fusion(sarf_fusion, channels):
    if sarf_fusion == 'corrected':
        return SarfFusion(channels)
    if sarf_fusion == 'plain':
        return SarfPlainControl(channels)
    raise ValueError('unsupported sarf_fusion type {!r}'.format(sarf_fusion))
