import sys
import math
from .res_unet_adrian import UNet as unet
from .res_unet_adrian import AuxiliarySaliencyDecoder
from .fr_u2 import FullResolutionMultiResU2
from .fr_u2_lite import FullResolutionMultiResU2Lite
from .cross_gate_fusion import FUSION_TYPES, build_cross_gate_fusion
from .sarf_fusion import SARF_FUSION_TYPES, build_sarf_fusion
from .proto_gate import PROTO_GATE_TYPES, build_proto_gate
from .dwt_fusion import DWT_FUSION_TYPES, DWT_STAGE_NAME, build_dwt_fusion
from .spectral_gate import SpectralGate, SPECTRAL_GATE_TYPES
from .msfpm_lite import MSFPMLite, MSFPM_LITE_TYPES
from .dsea_fusion import DSEAFusion, DSEA_FUSION_TYPES

import torch
import torch.nn.functional as F

# from .res_unet_adrian import WNet as wnet

SCALE_ORDER = ['quarter', 'half', 'full']
BRIDGE_TYPES = ['none', 'scalar', 'channel']
U2_ARCHS = ['unet', 'fr_multi']

# D024 caps the actual trainable count of standard W-Net with U-Net U2 at
# 150,000. The compound reference is informational; big W-Net and FR-U2 are
# legacy architectures outside this cap and remain constructible.
REFERENCE_COMPOUND_PARAMS = 83519
MAX_TOTAL_PARAMS = 150000


def _supported_scales(model_name):
    if model_name == 'wnet':
        return ['half', 'full']
    if model_name == 'big_wnet':
        return ['quarter', 'half', 'full']
    return []


def validate_cross_stage_bridge(cross_stage_bridge, cross_stage_bridge_scales, cross_stage_bridge_init, model_name):
    if cross_stage_bridge not in BRIDGE_TYPES:
        raise ValueError('cross_stage_bridge must be one of {}, got {!r}'.format(
            BRIDGE_TYPES, cross_stage_bridge))

    init = float(cross_stage_bridge_init)
    if not math.isfinite(init):
        raise ValueError('cross_stage_bridge_init must be finite, got {!r}'.format(cross_stage_bridge_init))

    supported = _supported_scales(model_name)

    if isinstance(cross_stage_bridge_scales, (list, tuple)):
        tokens = [str(t).strip() for t in cross_stage_bridge_scales]
    else:
        raw = str(cross_stage_bridge_scales).strip()
        tokens = [t.strip() for t in raw.split(',')] if raw else []

    if any(t == '' for t in tokens):
        raise ValueError('cross_stage_bridge_scales contains an empty token: {!r}'.format(
            cross_stage_bridge_scales))

    if 'all' in tokens:
        if len(tokens) != 1:
            raise ValueError("'all' cannot be combined with other scales: {!r}".format(
                cross_stage_bridge_scales))
        scales = list(supported)
    else:
        scales = tokens

    if len(set(scales)) != len(scales):
        raise ValueError('duplicate scales in cross_stage_bridge_scales: {!r}'.format(
            cross_stage_bridge_scales))

    for s in scales:
        if s not in SCALE_ORDER:
            raise ValueError('unknown scale {!r} in cross_stage_bridge_scales'.format(s))

    for s in scales:
        if s not in supported:
            raise ValueError('scale {!r} is not supported by model {!r} (supported: {})'.format(
                s, model_name, supported))

    if cross_stage_bridge != 'none' and model_name in ('unet', 'big_unet'):
        raise ValueError('cross-stage bridges are not supported for single U-Net model {!r}'.format(
            model_name))

    if cross_stage_bridge == 'none':
        if scales != supported or init != 0.0:
            raise ValueError(
                "cross_stage_bridge='none' requires the default scales ('all') and init 0.0")

    scales = sorted(scales, key=SCALE_ORDER.index)

    return cross_stage_bridge, scales, init


def validate_structural_saliency(structural_saliency, model_name, n_classes, in_c,
                                 structural_saliency_weight, structural_saliency_kernel,
                                 structural_saliency_sigma, structural_saliency_ratio):
    """Validate structural-saliency self-supervision settings.

    Only called when ``structural_saliency`` is enabled.  Raises ``ValueError``
    with an explicit explanation for every invalid condition.
    """
    if not structural_saliency:
        return
    if model_name not in ('wnet', 'big_wnet'):
        raise ValueError('Structural saliency currently supports only wnet and big_wnet.')
    if n_classes != 1:
        raise ValueError('Structural saliency currently supports only binary vessel segmentation (n_classes=1).')
    if in_c != 3:
        raise ValueError('Structural saliency requires RGB input (in_c=3).')

    weight = float(structural_saliency_weight)
    if not weight > 0:
        raise ValueError('structural_saliency_weight must be > 0.')
    if not math.isfinite(weight):
        raise ValueError('structural_saliency_weight must be finite.')

    kernel = int(structural_saliency_kernel)
    if not kernel > 0 or kernel % 2 == 0:
        raise ValueError('structural_saliency_kernel must be a positive odd integer.')

    sigma = float(structural_saliency_sigma)
    if not sigma > 0:
        raise ValueError('structural_saliency_sigma must be > 0.')
    if not math.isfinite(sigma):
        raise ValueError('structural_saliency_sigma must be finite.')

    ratio = float(structural_saliency_ratio)
    if not ratio > 0:
        raise ValueError('structural_saliency_ratio must be > 0.')
    if not math.isfinite(ratio):
        raise ValueError('structural_saliency_ratio must be finite.')


def validate_cross_gate_fusion(cross_gate_fusion, model_name, u2_arch):
    """Validate the opt-in U1-to-U2 half-scale fusion variant."""
    if cross_gate_fusion not in FUSION_TYPES:
        raise ValueError('cross_gate_fusion must be one of {}, got {!r}'.format(
            FUSION_TYPES, cross_gate_fusion))
    if cross_gate_fusion == 'none':
        return cross_gate_fusion
    if model_name not in ('wnet', 'big_wnet'):
        raise ValueError(
            'cross_gate_fusion is supported only for model_name "wnet" and "big_wnet"')
    if u2_arch != 'unet':
        raise ValueError(
            'cross_gate_fusion requires u2_arch="unet"; the FR-U2 variants have no '
            'decoder_additions seam')
    return cross_gate_fusion


def validate_sarf_fusion(sarf_fusion, cross_gate_fusion, model_name, u2_arch):
    """Validate the opt-in U1-to-U2 half-scale SARF-style fusion variant."""
    if sarf_fusion not in SARF_FUSION_TYPES:
        raise ValueError('sarf_fusion must be one of {}, got {!r}'.format(
            SARF_FUSION_TYPES, sarf_fusion))
    if sarf_fusion == 'none':
        return sarf_fusion
    if model_name not in ('wnet', 'big_wnet'):
        raise ValueError(
            'sarf_fusion is supported only for model_name "wnet" and "big_wnet"')
    if u2_arch != 'unet':
        raise ValueError(
            'sarf_fusion requires u2_arch="unet"; the FR-U2 variants have no '
            'decoder_additions seam')
    if cross_gate_fusion != 'none':
        raise ValueError(
            'sarf_fusion and cross_gate_fusion are mutually exclusive at the '
            'half-scale bridge; enable at most one of them')
    return sarf_fusion


def validate_proto_gate(proto_gate, model_name, u2_arch):
    """Validate the opt-in U2 decoder prototype channel gate variant."""
    if proto_gate not in PROTO_GATE_TYPES:
        raise ValueError('proto_gate must be one of {}, got {!r}'.format(
            PROTO_GATE_TYPES, proto_gate))
    if proto_gate == 'none':
        return proto_gate
    if model_name not in ('wnet', 'big_wnet'):
        raise ValueError(
            'proto_gate is supported only for model_name "wnet" and "big_wnet"')
    if u2_arch != 'unet':
        raise ValueError(
            'proto_gate requires u2_arch="unet"; the FR-U2 variants have no decoder seam')
    return proto_gate


def validate_dwt_fusion(dwt_fusion, model_name, u2_arch):
    """Validate the opt-in U2 bottleneck Haar-DWT split/fuse variant."""
    if dwt_fusion not in DWT_FUSION_TYPES:
        raise ValueError('dwt_fusion must be one of {}, got {!r}'.format(
            DWT_FUSION_TYPES, dwt_fusion))
    if dwt_fusion == 'none':
        return dwt_fusion
    if model_name not in ('wnet', 'big_wnet'):
        raise ValueError(
            'dwt_fusion is supported only for model_name "wnet" and "big_wnet"')
    if u2_arch != 'unet':
        raise ValueError(
            'dwt_fusion requires u2_arch="unet"; the FR-U2 variants have no '
            'encoder bottleneck seam')
    return dwt_fusion


def validate_param_budget(model, max_total=MAX_TOTAL_PARAMS,
                          reference_params=REFERENCE_COMPOUND_PARAMS):
    """Enforce D024 on every admitted config family; report legacy scopes.

    The cap uses the actual trainable model parameters, not the compound
    reference plus module deltas.  Admitted families (the standard W-Net
    scope, i.e. plain/compound references and every opt-in mechanism family)
    are rejected above ``max_total``.  The legacy excluded scopes
    (``excluded:big_wnet``, ``excluded:FR-U2``) remain constructible so old
    configs and checkpoints keep loading; their report says so explicitly and
    they are never admitted to the <= 150,000 research program.  Called at
    the end of ``wnet.__init__`` so factory AND direct construction are both
    enforced.  Returns the report for every W-Net variant.
    """
    if not hasattr(model, 'parameter_budget'):
        return None
    report = model.parameter_budget(reference_params=reference_params)
    report['max_total'] = int(max_total)
    if report['scope'] == 'standard_wnet' and report['total'] > report['max_total']:
        enabled = ', '.join(sorted(report['deltas'])) or 'none'
        raise ValueError(
            'D024 parameter budget exceeded: actual trainable {} > {} '
            '(enabled modules: {}; reference {}; opt-in deltas {})'.format(
                report['total'], report['max_total'], enabled,
                report['reference'], report['delta_total']))
    return report


def format_param_budget(report):
    """One-line, log-ready summary of a parameter-budget report."""
    if report is None:
        return 'param_budget: n/a'
    enabled = ','.join(
        '{}={}'.format(name, count)
        for name, count in sorted(report['deltas'].items())) or 'none'
    return ('param_budget: reference={reference} enabled=({enabled}) '
            'delta={delta_total} total={total} max_total={max_total} '
            'trainable={trainable} scope={scope}').format(
                reference=report['reference'], enabled=enabled,
                delta_total=report['delta_total'], total=report['total'],
                max_total=report['max_total'], trainable=report['trainable'],
                scope=report.get('scope', 'unspecified'))


def validate_u2_arch(u2_arch, fr_u2_base_channels, fr_u2_dilations,
                     model_name, cross_stage_bridge, fr_lite=False):
    if u2_arch not in U2_ARCHS:
        raise ValueError('u2_arch must be one of {}, got {!r}'.format(U2_ARCHS, u2_arch))

    if fr_lite:
        if u2_arch != 'fr_multi' or model_name != 'wnet':
            raise ValueError('FR-WNet-Lite requires model_name="wnet" and u2_arch="fr_multi".')
        if cross_stage_bridge != 'none':
            raise ValueError(
                'FR-WNet-Lite does not support A1 cross-stage bridges.\n'
                'Use --cross_stage_bridge none.')
        return 'fr_multi', 4, [1, 2, 1]

    try:
        base_channels = int(fr_u2_base_channels)
    except (TypeError, ValueError):
        raise ValueError('fr_u2_base_channels must be a positive integer')
    if isinstance(fr_u2_base_channels, float) and fr_u2_base_channels != base_channels:
        raise ValueError('fr_u2_base_channels must be a positive integer')
    if base_channels <= 0:
        raise ValueError('fr_u2_base_channels must be > 0')

    if isinstance(fr_u2_dilations, (list, tuple)):
        raw_dilations = list(fr_u2_dilations)
    else:
        raw = str(fr_u2_dilations).strip()
        raw_dilations = raw.split(',') if raw else []

    if len(raw_dilations) != 5:
        raise ValueError('fr_u2_dilations must contain exactly 5 values')
    try:
        dilations = [int(d) for d in raw_dilations]
    except (TypeError, ValueError):
        raise ValueError('fr_u2_dilations must contain positive integers')
    if any(isinstance(raw, float) and raw != parsed
           for raw, parsed in zip(raw_dilations, dilations)):
        raise ValueError('fr_u2_dilations must contain positive integers')
    if any(d <= 0 for d in dilations):
        raise ValueError('fr_u2_dilations must contain positive integers')

    if u2_arch == 'fr_multi':
        if model_name != 'wnet':
            raise ValueError('FR multi-resolution U2 is supported only for model_name="wnet".')
        if cross_stage_bridge != 'none':
            raise ValueError(
                'FR multi-resolution U2 does not support A1 cross-stage bridges.\n'
                'Set --cross_stage_bridge none.')
    elif base_channels != 8 or dilations != [1, 2, 4, 2, 1]:
        raise ValueError(
            'fr_u2_base_channels and fr_u2_dilations are only valid with u2_arch="fr_multi"')

    return u2_arch, base_channels, dilations


def validate_spectral_gate(spectral_gate, model_name, u2_arch='unet', fr_lite=False):
    """Validate the optional U2-bottleneck spectral-gate adapter settings."""
    if spectral_gate not in SPECTRAL_GATE_TYPES:
        raise ValueError('spectral_gate must be one of {}, got {!r}'.format(
            SPECTRAL_GATE_TYPES, spectral_gate))
    if spectral_gate == 'none':
        return 'none'
    if model_name not in ('wnet', 'big_wnet'):
        raise ValueError(
            'spectral_gate requires the W-Net U2 encoder (model_name wnet or big_wnet), '
            'got {!r}'.format(model_name))
    if fr_lite or u2_arch != 'unet':
        raise ValueError(
            'spectral_gate is not supported with the full-resolution multi-resolution U2; '
            'use u2_arch="unet"')
    return spectral_gate


def validate_msfpm_lite(msfpm_lite, model_name, spectral_gate='none', u2_arch='unet',
                        fr_lite=False):
    """Validate the optional U2-bottleneck multi-scale spectral block settings."""
    if msfpm_lite not in MSFPM_LITE_TYPES:
        raise ValueError('msfpm_lite must be one of {}, got {!r}'.format(
            MSFPM_LITE_TYPES, msfpm_lite))
    if msfpm_lite == 'none':
        return 'none'
    if spectral_gate not in (None, 'none'):
        raise ValueError(
            'msfpm_lite and spectral_gate both target the U2 bottleneck seam; '
            'enable at most one')
    if model_name != 'wnet':
        raise ValueError(
            'msfpm_lite is budgeted for the 32-channel U2 bottleneck (model_name '
            '"wnet"); at 64 channels (big_wnet) the slim module costs 79,025 '
            'parameters and exceeds the 25,000 module budget')
    if fr_lite or u2_arch != 'unet':
        raise ValueError(
            'msfpm_lite is not supported with the full-resolution multi-resolution U2; '
            'use u2_arch="unet"')
    return msfpm_lite


def validate_dsea_fusion(dsea_fusion, model_name, u2_arch='unet', fr_lite=False):
    """Validate the optional U1->U2 half-scale two-input fusion settings."""
    if dsea_fusion not in DSEA_FUSION_TYPES:
        raise ValueError('dsea_fusion must be one of {}, got {!r}'.format(
            DSEA_FUSION_TYPES, dsea_fusion))
    if dsea_fusion == 'none':
        return 'none'
    if model_name not in ('wnet', 'big_wnet'):
        raise ValueError(
            'dsea_fusion requires the W-Net U1/U2 pair (model_name wnet or big_wnet), '
            'got {!r}'.format(model_name))
    if fr_lite or u2_arch != 'unet':
        raise ValueError(
            'dsea_fusion is not supported with the full-resolution multi-resolution U2; '
            'use u2_arch="unet"')
    return dsea_fusion


def get_arch_options(cfg):
    if cfg is None:
        cfg = {}
    if isinstance(cfg, dict):
        get = cfg.get
    else:
        get = lambda k, d=None: getattr(cfg, k, d)
    return {
        'u2_arch': get('u2_arch', 'unet'),
        'fr_u2_base_channels': get('fr_u2_base_channels', 8),
        'fr_u2_dilations': get('fr_u2_dilations', '1,2,4,2,1'),
        'fr_lite': get('fr_lite', False),
        'cross_stage_bridge': get('cross_stage_bridge', 'none'),
        'cross_stage_bridge_scales': get('cross_stage_bridge_scales', 'all'),
        'cross_stage_bridge_init': get('cross_stage_bridge_init', 0.0),
        'structural_saliency': get('structural_saliency', False),
        'cross_gate_fusion': get('cross_gate_fusion', 'none'),
        'sarf_fusion': get('sarf_fusion', 'none'),
        'proto_gate': get('proto_gate', 'none'),
        'dwt_fusion': get('dwt_fusion', 'none'),
        'spectral_gate': get('spectral_gate', 'none'),
        'msfpm_lite': get('msfpm_lite', 'none'),
        'dsea_fusion': get('dsea_fusion', 'none'),
    }


def set_eval_mode(model):
    # W-Net models carry a `mode` attribute that switches forward() between the
    # training tuple (x1, x2) and the inference logits tensor. Single U-Net
    # models have no such attribute and already return logits directly.
    if hasattr(model, 'mode'):
        model.mode = 'eval'
    return model


def get_arch_from_config(cfg, in_c=3, n_classes=1, device=None):
    """Reconstruct and prepare a model from a serialized experiment config."""
    if cfg is None:
        cfg = {}
    model_name = cfg.get('model_name', 'wnet') if isinstance(cfg, dict) else getattr(cfg, 'model_name', 'wnet')
    model = get_arch(
        model_name,
        in_c=in_c,
        n_classes=n_classes,
        **get_arch_options(cfg),
    )
    set_eval_mode(model)
    if device is not None:
        model = model.to(device)
    return model


class _BridgeGateContainer(torch.nn.Module):
    # A minimal parameter container that permits the semantic scale name 'half',
    # which collides with the reserved nn.Module.half() method and therefore
    # cannot be used as a plain ParameterDict key. Parameters are registered
    # directly into _parameters so their state-dict names stay predictable
    # (bridge_gates.half, bridge_gates.full, ...).
    def __init__(self):
        super().__init__()
        self._gate_names = []

    def add(self, name, param):
        self._parameters[name] = param
        self._gate_names.append(name)

    def items(self):
        return [(n, self._parameters[n]) for n in self._gate_names]

    def values(self):
        return [self._parameters[n] for n in self._gate_names]

    def __getitem__(self, name):
        return self._parameters[name]

    def __contains__(self, name):
        return name in self._parameters


class _FusionModuleContainer(torch.nn.Module):
    # Module counterpart of _BridgeGateContainer. The semantic scale name
    # 'half' collides with the reserved nn.Module.half() method, so modules
    # are registered directly into _modules and reached by subscript. Their
    # state-dict names stay predictable (fusion_modules.half.<...>).
    def __init__(self):
        super().__init__()
        self._fusion_names = []

    def add(self, name, module):
        self._modules[name] = module
        self._fusion_names.append(name)

    def items(self):
        return [(n, self._modules[n]) for n in self._fusion_names]

    def __getitem__(self, name):
        return self._modules[name]

    def __contains__(self, name):
        return name in self._modules


class _ProtoGateContainer(torch.nn.Module):
    # Same registration strategy as _FusionModuleContainer, for the U2 decoder
    # prototype gates. State-dict names are proto_gate_modules.<scale>.<...>.
    def __init__(self):
        super().__init__()
        self._proto_gate_names = []

    def add(self, name, module):
        self._modules[name] = module
        self._proto_gate_names.append(name)

    def items(self):
        return [(n, self._modules[n]) for n in self._proto_gate_names]

    def __getitem__(self, name):
        return self._modules[name]

    def __contains__(self, name):
        return name in self._modules


class wnet(torch.nn.Module):
    def __init__(self, n_classes=1, in_c=3, layers=(8,16,32), conv_bridge=True, shortcut=True, mode='train',
                 cross_stage_bridge='none', cross_stage_bridge_scales='all', cross_stage_bridge_init=0.0,
                 structural_saliency=False, u2_arch='unet', fr_u2_base_channels=8,
                 fr_u2_dilations=(1, 2, 4, 2, 1), fr_lite=False,
                 cross_gate_fusion='none', proto_gate='none', dwt_fusion='none',
                 spectral_gate='none', dsea_fusion='none', sarf_fusion='none',
                 msfpm_lite='none'):
        super(wnet, self).__init__()
        if fr_lite:
            if len(layers) != 3:
                raise ValueError('FR-WNet-Lite requires the three-level wnet architecture.')
            if cross_stage_bridge != 'none':
                raise ValueError(
                    'FR-WNet-Lite does not support A1 cross-stage bridges.\n'
                    'Use --cross_stage_bridge none.')
            u2_arch = 'fr_multi'
            fr_u2_base_channels = 4
            fr_u2_dilations = (1, 2, 1)
        model_name = ('wnet' if len(layers) == 3 and layers[-1] == 32
                      else 'big_wnet')
        validate_spectral_gate(spectral_gate, model_name, u2_arch=u2_arch,
                               fr_lite=fr_lite)
        validate_msfpm_lite(msfpm_lite, model_name, spectral_gate=spectral_gate,
                            u2_arch=u2_arch, fr_lite=fr_lite)
        validate_dsea_fusion(dsea_fusion, model_name, u2_arch=u2_arch,
                             fr_lite=fr_lite)
        if cross_gate_fusion not in FUSION_TYPES:
            raise ValueError('cross_gate_fusion must be one of {}, got {!r}'.format(
                FUSION_TYPES, cross_gate_fusion))
        if cross_gate_fusion != 'none' and u2_arch != 'unet':
            raise ValueError(
                'cross_gate_fusion requires u2_arch="unet"; the FR-U2 variants have no '
                'decoder_additions seam')
        if sarf_fusion not in SARF_FUSION_TYPES:
            raise ValueError('sarf_fusion must be one of {}, got {!r}'.format(
                SARF_FUSION_TYPES, sarf_fusion))
        if sarf_fusion != 'none' and u2_arch != 'unet':
            raise ValueError(
                'sarf_fusion requires u2_arch="unet"; the FR-U2 variants have no '
                'decoder_additions seam')
        if sarf_fusion != 'none' and cross_gate_fusion != 'none':
            raise ValueError(
                'sarf_fusion and cross_gate_fusion are mutually exclusive at the '
                'half-scale bridge; enable at most one of them')
        if proto_gate not in PROTO_GATE_TYPES:
            raise ValueError('proto_gate must be one of {}, got {!r}'.format(
                PROTO_GATE_TYPES, proto_gate))
        if proto_gate != 'none' and u2_arch != 'unet':
            raise ValueError(
                'proto_gate requires u2_arch="unet"; the FR-U2 variants have no decoder seam')
        if dwt_fusion not in DWT_FUSION_TYPES:
            raise ValueError('dwt_fusion must be one of {}, got {!r}'.format(
                DWT_FUSION_TYPES, dwt_fusion))
        if dwt_fusion != 'none' and u2_arch != 'unet':
            raise ValueError(
                'dwt_fusion requires u2_arch="unet"; the FR-U2 variants have no '
                'encoder bottleneck seam')
        self.unet1 = unet(in_c=in_c, n_classes=n_classes, layers=layers, conv_bridge=conv_bridge, shortcut=shortcut)
        if u2_arch == 'unet':
            self.unet2 = unet(in_c=in_c+n_classes, n_classes=n_classes, layers=layers, conv_bridge=conv_bridge, shortcut=shortcut)
        elif u2_arch == 'fr_multi':
            if fr_lite:
                self.unet2 = FullResolutionMultiResU2Lite(
                    in_c=in_c + n_classes,
                    n_classes=n_classes,
                )
            else:
                self.unet2 = FullResolutionMultiResU2(
                    in_c=in_c + n_classes,
                    n_classes=n_classes,
                    base_channels=fr_u2_base_channels,
                    dilations=fr_u2_dilations,
                )
        else:
            raise ValueError('unsupported u2_arch {!r}'.format(u2_arch))

        self.spectral_gate = None
        if spectral_gate != 'none':
            # This adapter is opt-in.  Saving and restoring the global torch RNG
            # state around this construction keeps later initialization and the
            # training augmentation stream identical to the disabled path.
            rng_state = torch.get_rng_state()
            try:
                self.spectral_gate = SpectralGate(layers[-1], spectral_gate)
            finally:
                torch.set_rng_state(rng_state)

        self.msfpm_lite = None
        if msfpm_lite != 'none':
            # Same RNG-isolation policy as the spectral gate: opt-in adapter
            # construction must not shift later initialization or augmentation.
            rng_state = torch.get_rng_state()
            try:
                self.msfpm_lite = MSFPMLite(layers[-1], msfpm_lite)
            finally:
                torch.set_rng_state(rng_state)

        self.n_classes = n_classes
        self.mode = mode
        self.u2_arch = u2_arch
        self.fr_lite = bool(fr_lite)
        self.budget_scope = ('excluded:big_wnet' if len(layers) != 3 else
                             'excluded:FR-U2' if u2_arch != 'unet' else
                             'standard_wnet')
        self.cross_stage_bridge = cross_stage_bridge
        self.cross_stage_bridge_scales = cross_stage_bridge_scales
        self.cross_stage_bridge_init = cross_stage_bridge_init
        self.structural_saliency = bool(structural_saliency)
        self.cross_gate_fusion = cross_gate_fusion
        self.sarf_fusion = sarf_fusion
        self.proto_gate = proto_gate
        self.dwt_fusion = dwt_fusion
        self.dwt_stage_name = DWT_STAGE_NAME
        self.dwt_fusion_channels = layers[-1]

        if self.structural_saliency:
            self.saliency_decoder = AuxiliarySaliencyDecoder(
                layers=layers,
                output_channels=in_c,
                conv_bridge=conv_bridge,
                shortcut=shortcut,
            )

        decoder_channels = list(reversed(layers))[1:]
        scale_names = SCALE_ORDER[-len(decoder_channels):]

        self.dsea_fusion = None
        self.dsea_fusion_stage_index = None
        if dsea_fusion != 'none':
            # The fusion is inserted at the half-scale decoder stage (16
            # channels for both wnet and big_wnet) and consumes the post-A1
            # U2 decoder feature.  Save/restore the global torch RNG around
            # construction so the disabled path and the later training
            # augmentation stream are unchanged.
            if 'half' not in scale_names:
                raise ValueError('dsea_fusion requires a decoder half-scale stage')
            stage_index = scale_names.index('half')
            rng_state = torch.get_rng_state()
            try:
                self.dsea_fusion = DSEAFusion(
                    decoder_channels[stage_index], dsea_fusion)
            finally:
                torch.set_rng_state(rng_state)
            self.dsea_fusion_stage_index = stage_index

        if isinstance(cross_stage_bridge_scales, (list, tuple)):
            selected = [str(s).strip() for s in cross_stage_bridge_scales]
        else:
            raw = str(cross_stage_bridge_scales).strip()
            if raw == 'all':
                selected = list(scale_names)
            else:
                selected = [s.strip() for s in raw.split(',')] if raw else []

        self.bridge_stage_names = {}
        self.bridge_gates = _BridgeGateContainer()

        if cross_stage_bridge != 'none':
            for scale_name in selected:
                stage_index = scale_names.index(scale_name)
                channels = decoder_channels[stage_index]
                self.bridge_stage_names[stage_index] = scale_name
                if cross_stage_bridge == 'scalar':
                    self.bridge_gates.add(scale_name, torch.nn.Parameter(
                        torch.full((), float(cross_stage_bridge_init))))
                elif cross_stage_bridge == 'channel':
                    self.bridge_gates.add(scale_name, torch.nn.Parameter(
                        torch.full((1, channels, 1, 1), float(cross_stage_bridge_init))))

        # Isolate each optional module so enabling one cannot change another's
        # initial weights or the downstream augmentation/shuffle RNG stream.
        self.fusion_modules = None
        self.fusion_stage_index = None
        if cross_gate_fusion != 'none':
            rng_state = torch.get_rng_state()
            try:
                fusion_stage_index = scale_names.index('half')
                fusion_modules = _FusionModuleContainer()
                fusion_modules.add('half', build_cross_gate_fusion(
                    cross_gate_fusion, decoder_channels[fusion_stage_index]))
                self.fusion_modules = fusion_modules
                self.fusion_stage_index = fusion_stage_index
            finally:
                torch.set_rng_state(rng_state)

        self.sarf_fusion_modules = None
        self.sarf_fusion_stage_index = None
        if sarf_fusion != 'none':
            rng_state = torch.get_rng_state()
            try:
                sarf_stage_index = scale_names.index('half')
                sarf_modules = _FusionModuleContainer()
                sarf_modules.add('half', build_sarf_fusion(
                    sarf_fusion, decoder_channels[sarf_stage_index]))
                self.sarf_fusion_modules = sarf_modules
                self.sarf_fusion_stage_index = sarf_stage_index
            finally:
                torch.set_rng_state(rng_state)

        self.proto_gate_modules = None
        self.proto_gate_stage_names = {}
        if proto_gate != 'none':
            rng_state = torch.get_rng_state()
            try:
                proto_gate_modules = _ProtoGateContainer()
                for scale_name in ('half', 'full'):
                    if scale_name not in scale_names:
                        continue
                    stage_index = scale_names.index(scale_name)
                    proto_gate_modules.add(scale_name, build_proto_gate(
                        proto_gate, decoder_channels[stage_index]))
                    self.proto_gate_stage_names[stage_index] = scale_name
                self.proto_gate_modules = proto_gate_modules
            finally:
                torch.set_rng_state(rng_state)

        self.dwt_fusion_module = None
        if dwt_fusion != 'none':
            rng_state = torch.get_rng_state()
            try:
                self.dwt_fusion_module = build_dwt_fusion(
                    dwt_fusion, layers[-1])
            finally:
                torch.set_rng_state(rng_state)

        # Ticket 53 fix 5c: the D024 budget is enforced at direct construction
        # as well as in the factory, for every admitted config family (the
        # standard W-Net scope).  This call adds no RNG draws.
        validate_param_budget(self)

    def _u1_input(self, x):
        """Adapt odd FR inputs without changing the existing U1 module.

        The original U1 uses two stride-2 encoder stages and cannot concatenate
        its decoder skips for non-multiple-of-four spatial sizes.  Padding is
        therefore kept at this W-Net boundary, and the U1 logits are cropped
        before constructing the unchanged ``torch.cat([x, x1], dim=1)`` input
        relationship for FR-U2.  U1's class, weights, and topology are not
        modified.
        """
        if self.u2_arch != 'fr_multi':
            return x, None
        height, width = x.shape[-2:]
        padded_height = (height + 3) // 4 * 4
        padded_width = (width + 3) // 4 * 4
        if (padded_height, padded_width) == (height, width):
            return x, None
        return F.pad(x, (0, padded_width - width, 0, padded_height - height)), (height, width)

    @staticmethod
    def _crop_to_input(x, spatial_size):
        if spatial_size is None:
            return x
        return x[..., :spatial_size[0], :spatial_size[1]]

    def _build_bridge_additions(self, u1_decoder_features):
        additions = [None] * len(u1_decoder_features)
        for stage_index, scale_name in self.bridge_stage_names.items():
            gate = self.bridge_gates[scale_name]
            additions[stage_index] = gate * u1_decoder_features[stage_index]
        return additions

    def _needs_u1_decoder_features(self):
        return (self.cross_stage_bridge != 'none'
                or self.cross_gate_fusion != 'none'
                or self.sarf_fusion != 'none'
                or self.dsea_fusion is not None)

    def _build_decoder_kwargs(self, u1_decoder_features):
        kwargs = {}
        if self.cross_stage_bridge != 'none':
            kwargs['decoder_additions'] = tuple(
                self._build_bridge_additions(u1_decoder_features))
        if self.cross_gate_fusion != 'none':
            fusions = [None] * len(u1_decoder_features)
            fusions[self.fusion_stage_index] = self.fusion_modules['half']
            kwargs['decoder_fusions'] = tuple(fusions)
            kwargs['decoder_fusion_inputs'] = tuple(u1_decoder_features)
        elif self.sarf_fusion != 'none':
            fusions = [None] * len(u1_decoder_features)
            fusions[self.sarf_fusion_stage_index] = self.sarf_fusion_modules['half']
            kwargs['decoder_fusions'] = tuple(fusions)
            kwargs['decoder_fusion_inputs'] = tuple(u1_decoder_features)
        if self.dsea_fusion is not None:
            if u1_decoder_features is None:
                raise RuntimeError('dsea fusion requires U1 decoder features')
            kwargs['stage_fusion'] = self.dsea_fusion
            kwargs['stage_fusion_index'] = self.dsea_fusion_stage_index
            kwargs['stage_fusion_input'] = \
                u1_decoder_features[self.dsea_fusion_stage_index]
        if self.proto_gate != 'none':
            gates = [None] * len(self.unet2.up_path)
            for stage_index, scale_name in self.proto_gate_stage_names.items():
                gates[stage_index] = self.proto_gate_modules[scale_name]
            kwargs['decoder_gates'] = tuple(gates)
        if self.dwt_fusion != 'none':
            kwargs['bottleneck_transform'] = self.dwt_fusion_module
        if self.spectral_gate is not None:
            kwargs['bottleneck_adapter'] = self.spectral_gate
        elif self.msfpm_lite is not None:
            kwargs['bottleneck_adapter'] = self.msfpm_lite
        return kwargs

    def _u2_forward(self, u2_input, u1_decoder_features):
        kwargs = self._build_decoder_kwargs(u1_decoder_features)
        if kwargs:
            return self.unet2(u2_input, **kwargs)
        return self.unet2(u2_input)

    def forward(self, x):
        structural_enabled = (
            self.structural_saliency and self.training and self.mode == 'train')
        needs_features = self._needs_u1_decoder_features()

        if structural_enabled:
            u1_input, spatial_size = self._u1_input(x)
            bottleneck, u1_skips = self.unet1.encode(u1_input)

            if needs_features:
                x1, u1_decoder_features = self.unet1.decode(
                    bottleneck, u1_skips, return_decoder_features=True)
            else:
                x1 = self.unet1.decode(bottleneck, u1_skips)
                u1_decoder_features = None

            saliency = self.saliency_decoder(bottleneck, u1_skips)
            x1 = self._crop_to_input(x1, spatial_size)
            saliency = self._crop_to_input(saliency, spatial_size)

            u2_input = torch.cat([x, x1], dim=1)
            x2 = self._u2_forward(u2_input, u1_decoder_features)

            return x1, x2, saliency

        if not needs_features:
            u1_input, spatial_size = self._u1_input(x)
            x1 = self._crop_to_input(self.unet1(u1_input), spatial_size)
            u2_input = torch.cat([x, x1], dim=1)
            x2 = self._u2_forward(u2_input, None)
        else:
            x1, u1_decoder_features = self.unet1(x, return_decoder_features=True)
            x2 = self._u2_forward(
                torch.cat([x, x1], dim=1), u1_decoder_features)

        if self.mode != 'train':
            return x2
        return x1, x2

    def bridge_gate_summary(self):
        if self.cross_stage_bridge == 'none':
            return None
        summary = {}
        for scale_name, gate in self.bridge_gates.items():
            if self.cross_stage_bridge == 'scalar':
                summary[scale_name] = float(gate.detach().cpu().item())
            else:
                g = gate.detach().cpu()
                summary[scale_name] = {
                    'min': float(g.min().item()),
                    'mean': float(g.mean().item()),
                    'max': float(g.max().item()),
                    'l2_norm': float(g.norm().item()),
                }
        return summary

    def opt_in_param_deltas(self):
        """Trainable-parameter delta contributed by every enabled module."""
        def _count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        deltas = {}
        if self.cross_gate_fusion != 'none':
            deltas['cross_gate_fusion'] = _count(self.fusion_modules)
        if self.sarf_fusion != 'none':
            deltas['sarf_fusion'] = _count(self.sarf_fusion_modules)
        if self.proto_gate != 'none':
            deltas['proto_gate'] = _count(self.proto_gate_modules)
        if self.dwt_fusion != 'none':
            deltas['dwt_fusion'] = _count(self.dwt_fusion_module)
        if self.spectral_gate is not None:
            deltas['spectral_gate'] = _count(self.spectral_gate)
        if self.msfpm_lite is not None:
            deltas['msfpm_lite'] = _count(self.msfpm_lite)
        if self.dsea_fusion is not None:
            deltas['dsea_fusion'] = _count(self.dsea_fusion)
        return deltas

    def parameter_budget(self, reference_params=REFERENCE_COMPOUND_PARAMS):
        """Report actual trainable count, reference, module deltas and scope."""
        deltas = self.opt_in_param_deltas()
        delta_total = sum(deltas.values())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'reference': int(reference_params),
            'deltas': deltas,
            'delta_total': delta_total,
            'total': trainable,
            'max_total': int(MAX_TOTAL_PARAMS),
            'trainable': trainable,
            'scope': self.budget_scope,
        }


def get_arch(model_name, in_c=3, n_classes=1,
             cross_stage_bridge='none', cross_stage_bridge_scales='all', cross_stage_bridge_init=0.0,
             structural_saliency=False, u2_arch='unet', fr_u2_base_channels=8,
             fr_u2_dilations=(1, 2, 4, 2, 1), fr_lite=False,
             cross_gate_fusion='none', proto_gate='none', dwt_fusion='none',
             spectral_gate='none', dsea_fusion='none', sarf_fusion='none',
             msfpm_lite='none'):

    if fr_lite:
        u2_arch = 'fr_multi'
        fr_u2_base_channels = 4
        fr_u2_dilations = [1, 2, 1]

    cross_stage_bridge, scales, init = validate_cross_stage_bridge(
        cross_stage_bridge, cross_stage_bridge_scales, cross_stage_bridge_init, model_name)
    u2_arch, fr_u2_base_channels, fr_u2_dilations = validate_u2_arch(
        u2_arch, fr_u2_base_channels, fr_u2_dilations, model_name,
        cross_stage_bridge, fr_lite=fr_lite)
    cross_gate_fusion = validate_cross_gate_fusion(
        cross_gate_fusion, model_name, u2_arch)
    sarf_fusion = validate_sarf_fusion(
        sarf_fusion, cross_gate_fusion, model_name, u2_arch)
    proto_gate = validate_proto_gate(proto_gate, model_name, u2_arch)
    dwt_fusion = validate_dwt_fusion(dwt_fusion, model_name, u2_arch)
    spectral_gate = validate_spectral_gate(
        spectral_gate, model_name, u2_arch=u2_arch, fr_lite=fr_lite)
    msfpm_lite = validate_msfpm_lite(
        msfpm_lite, model_name, spectral_gate=spectral_gate,
        u2_arch=u2_arch, fr_lite=fr_lite)
    dsea_fusion = validate_dsea_fusion(
        dsea_fusion, model_name, u2_arch=u2_arch, fr_lite=fr_lite)

    if model_name == 'unet':
        model = unet(in_c=in_c, n_classes=n_classes, layers=[8,16,32], conv_bridge=True, shortcut=True)
    elif model_name == 'big_unet':
        model = unet(in_c=in_c, n_classes=n_classes, layers=[12,24,48], conv_bridge=True, shortcut=True)
    elif model_name == 'wnet':
        model = wnet(in_c=in_c, n_classes=n_classes, layers=[8,16,32], conv_bridge=True, shortcut=True,
                      cross_stage_bridge=cross_stage_bridge, cross_stage_bridge_scales=scales,
                      cross_stage_bridge_init=init, structural_saliency=structural_saliency,
                      u2_arch=u2_arch, fr_u2_base_channels=fr_u2_base_channels,
                      fr_u2_dilations=fr_u2_dilations, fr_lite=fr_lite,
                      cross_gate_fusion=cross_gate_fusion,
                      sarf_fusion=sarf_fusion, proto_gate=proto_gate,
                      dwt_fusion=dwt_fusion, spectral_gate=spectral_gate,
                      msfpm_lite=msfpm_lite, dsea_fusion=dsea_fusion)
    elif model_name == 'big_wnet':
        model = wnet(in_c=in_c, n_classes=n_classes, layers=[8,16,32,64], conv_bridge=True, shortcut=True,
                      cross_stage_bridge=cross_stage_bridge, cross_stage_bridge_scales=scales,
                      cross_stage_bridge_init=init, structural_saliency=structural_saliency,
                      u2_arch=u2_arch, fr_u2_base_channels=fr_u2_base_channels,
                      fr_u2_dilations=fr_u2_dilations, fr_lite=fr_lite,
                      cross_gate_fusion=cross_gate_fusion,
                      sarf_fusion=sarf_fusion, proto_gate=proto_gate,
                      dwt_fusion=dwt_fusion, spectral_gate=spectral_gate,
                      msfpm_lite=msfpm_lite, dsea_fusion=dsea_fusion)

    else: sys.exit('not a valid model_name, check models.get_model.py')

    # Explicit factory-level budget validation for every W-Net family
    # (constructor validation covers direct construction as well).
    if model_name in ('wnet', 'big_wnet'):
        validate_param_budget(model)

    return model
if __name__ == '__main__':
    import time
    batch_size = 1
    batch = torch.zeros([batch_size, 1, 80, 80], dtype=torch.float32)
    model = get_arch('unet')
    print("Total params: {0:,}".format(sum(p.numel() for p in model.parameters() if p.requires_grad)))
    print('Forward pass (bs={:d}) when running in the cpu:'.format(batch_size))
    start_time = time.time()
    logits = model(batch)
    print("--- %s seconds ---" % (time.time() - start_time))
