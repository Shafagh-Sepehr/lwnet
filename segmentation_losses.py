"""Independent, composable segmentation losses for LwNet vessel segmentation.

Implements the fixed-weight objective (the default, historical behavior)

    total = w_bce * bce + w_dice * soft_dice + w_cldice * soft_cldice
            + w_boundary * boundary

plus an opt-in adaptive clDice weight (``loss_cldice_mode='adaptive'``)
described under "Adaptive clDice weight" below.  The module is deliberately
self-contained: it knows nothing about FreeSDG, Raffe, HFC, augmentation
modes, image representations, or the training script.  It receives binary
segmentation logits, labels, and optional precomputed ground-truth
signed-distance maps; nothing else.  Vanilla LwNet and every augmentation
variant use exactly the same criterion.

Conventions (inspection of this checkout)
-----------------------------------------
* Model heads emit logits (final 1x1 convs, no activation); ``sigmoid`` is
  computed here exactly once when any probability-based term is enabled.
  BCE always receives raw logits, preserving the original operation and
  dtype behavior of the replaced ``BCEWithLogitsLoss()``.
* Shapes are ``[B, 1, H, W]``; ``[B, H, W]`` labels are adapted once at
  this boundary.  Accidental channel broadcasting and spatial mismatches
  are rejected.
* The existing pipeline supervises the full rectangle: the dataset zeroes
  labels outside the retinal FOV (that exterior is trained as background)
  and the original BCE used a plain mean over all pixels.  No spatial
  validity mask exists anywhere in the loss path, so none is introduced
  here.  Note the documented artificial edge this creates: vessels cut by
  the FOV boundary terminate at an artificial background edge which
  participates in skeletons and distance maps like any other boundary.
* A fixed epsilon of ``1e-6`` is used in all soft terms.
* Soft-term math runs in float32; prediction gradients stay connected.
* The geometric terms require binary labels.  Fractional targets (the
  pseudo-label mode built by ``--csv_test``/``--path_test_preds``) are
  rejected with an explicit error rather than silently thresholded.

References / attribution
------------------------
* The soft-clDice term and the soft-skeleton construction are adapted from
  the official clDice implementation: https://github.com/jocpae/clDice
  (Cloux et al., "clDice - a Novel Topology-Preserving Loss Function for
  Tubular Structure Segmentation").
  This is our validated-form soft-clDice term -- skeleton-aware soft Dice on
  probabilities (tprec/tsens harmonic mean) with an iterated soft skeleton --
  and NOT a reproduction of FDPR-DBNet.  FDPR's printed total-variation
  connectivity surrogate is uncomposed and is not implemented here.
  Deliberate deviations from the upstream reference, preserved so this
  project's ``bce_cldice020_i10`` control runs stay reproducible:
  erosion is a 3x3 square min-pool (upstream uses the min of directional
  1x3 and 3x1 erosions); residual terms accumulate additively (upstream's
  current code saturates each skeleton pixel at 1); soft terms use
  ``eps=1e-6`` (upstream ``smooth=1.0``) and reduce per image then average.
  The clDice metric formula itself (tprec, tsens, 2*P*S/(P+S)) is unchanged.
* The signed-distance boundary term follows the Kervadec-style
  probability-times-distance objective and the discrete distance-map
  convention of https://github.com/LIVIAETS/boundary-loss (utils.py).
* The adaptive clDice weight (``loss_cldice_mode='adaptive'``) is a
  THIRD-PARTY-inspired reconstruction of DECL / DECL-clDice (SPIE Medical
  Imaging 2026, presentation 13925-56): DECL's exact feedback rule is not in
  hand, so the rule stated below is this project's documented reconstruction,
  not a reproduction of DECL and not an FSE-Mamba or FDPR-DBNet mechanism.

Adaptive clDice weight (loss-only; no parameters)
-------------------------------------------------
The default ``fixed`` mode multiplies the clDice term by ``loss_cldice_weight``
exactly as before.  ``adaptive`` mode replaces that multiplier per forward
call with a detached topology-similarity feedback weight::

    S_batch = clamp(1 - L_cldice_batch, 0, 1)          # detached; 0=poor, 1=good
    S_ema   = 0.9 * S_ema + 0.1 * S_batch              # first call sets S_ema
    w_eff   = clamp(w0 * (1 + kappa * (1 - S_ema)), 0, 2 * w0)

where ``w0 = loss_cldice_weight`` and ``kappa = loss_cldice_kappa >= 0``.
This running topology-error scaling was chosen over cycle annealing because
it needs no epoch/cycle bookkeeping, behaves identically under any scheduler
or cycle count, is bounded, and reacts to what the model currently predicts
rather than to wall-clock training progress.  Poor topology (small ``S_ema``)
raises the weight toward ``2 * w0``; good topology (``S_ema`` near 1) relaxes
it toward ``w0``.  With ``kappa == 0`` the effective weight equals ``w0``
exactly, so adaptive reproduces fixed-mode values.  All other terms are
untouched: the total remains ``w_bce*bce + w_dice*dice + w_eff*cldice +
w_boundary*boundary``, so adaptive composes with BCE/Dice/boundary exactly as
the fixed term did.  The EMA is state on the criterion (a non-persistent buffer, hence no
parameters and no checkpoint-format change); it updates only while the module
is in training mode, so validation forwards do not contaminate it.  The rule
is deterministic: it consumes no RNG and depends only on the batch clDice value
and the module's own history.  Adaptive mode requires
``loss_cldice_weight > 0``.  Reported ``components`` gain a
``cldice_w_eff`` entry in adaptive mode only.

Known interaction: ``wnet`` evaluates the criterion once per head, so a single
training batch advances the EMA twice; the two heads then use slightly
different effective weights.  The extra ``cldice_w_eff`` component is also
summed across heads by ``train_cyclical.run_one_epoch``, so its logged value
is a per-head sum rather than a single batch weight.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: Fixed smoothing epsilon for all soft terms.
EPS = 1e-6

#: Tolerance separating genuine binary labels {0, 1} from fractional
#: (pseudo-label) targets.  Labels are exactly 0.0/1.0 on the GT path;
#: pseudo-labels land anywhere in [0, 1], so 1e-3 separates them robustly.
_BINARY_TOL = 1e-3

FRACTIONAL_LABEL_ERROR = (
    'Geometric loss terms (soft Dice / soft-clDice / boundary) require binary '
    'targets in {0, 1}, but fractional labels were found. This happens in the '
    'pseudo-label training mode (--csv_test / --path_test_preds), whose '
    'supervision mixes continuous predictions into the vessel label. That '
    'mode is rejected for geometric losses until its supervision is '
    'explicitly defined; train it with BCE only.')

#: Resolved defaults for old configs that predate the loss flags.
LOSS_DEFAULTS = {
    'loss_bce_weight': 1.0,
    'loss_dice_weight': 0.0,
    'loss_cldice_weight': 0.0,
    'loss_boundary_weight': 0.0,
    'loss_cldice_iters': 10,
    'loss_cldice_mode': 'fixed',
    'loss_cldice_kappa': 1.0,
}

#: Supported clDice weighting modes (ticket 33).
CLDICE_MODES = ('fixed', 'adaptive')

#: Exponential-moving-average coefficient for the adaptive clDice weight.
CLDICE_ADAPTIVE_EMA_ALPHA = 0.9


def validate_cldice_options(cldice_mode, cldice_kappa, cldice_weight):
    """Validate ticket-33 clDice weighting options and return resolved values.

    ``fixed`` (the default) must remain the byte-identical historical path.
    ``adaptive`` is this project's documented third-party-inspired
    reconstruction and requires a positive clDice weight to modulate.
    """
    if cldice_mode not in CLDICE_MODES:
        raise ValueError('loss_cldice_mode must be one of {}, got {!r}'
                         .format(CLDICE_MODES, cldice_mode))
    kappa = float(cldice_kappa)
    if not math.isfinite(kappa) or kappa < 0:
        raise ValueError('loss_cldice_kappa must be finite and nonnegative, got {!r}'
                         .format(cldice_kappa))
    if cldice_mode == 'adaptive' and float(cldice_weight) <= 0:
        raise ValueError('loss_cldice_mode adaptive requires a positive '
                         'loss_cldice_weight (got {!r}); there is no clDice term '
                         'to reweight'.format(cldice_weight))
    return cldice_mode, kappa


def check_binary_labels(target, tol=_BINARY_TOL):
    """Raise ``ValueError`` if ``target`` contains values outside {0, 1}.

    Used on the geometric-loss path only (BCE-only behavior is unchanged and
    keeps accepting whatever targets it accepted before).
    """
    bad = ((target > tol) & (target < 1.0 - tol)) | (target < 0.0) | (target > 1.0)
    if bool(bad.any()):
        raise ValueError(FRACTIONAL_LABEL_ERROR)


# ---------------------------------------------------------------------------
# Foreground soft Dice
# ---------------------------------------------------------------------------

def soft_dice_loss(probs, target, eps=EPS):
    """Foreground soft Dice, reduced per image then averaged over the batch.

    ``dice_i = 1 - (2 * sum(p_i * y_i) + eps) / (sum(p_i) + sum(y_i) + eps)``

    Linear denominator (not squared probabilities).  Empty-target samples
    stay in this term with the same formula and are averaged over the
    original batch; BCE is particularly useful for learning on such samples.
    """
    b = probs.shape[0]
    p = probs.reshape(b, -1)
    y = target.reshape(b, -1)
    inter = (p * y).sum(dim=1)
    denom = p.sum(dim=1) + y.sum(dim=1)
    dice = 1.0 - (2.0 * inter + eps) / (denom + eps)
    return dice.mean()


# ---------------------------------------------------------------------------
# soft-clDice topology term
# ---------------------------------------------------------------------------

def _soft_erode(img):
    return -F.max_pool2d(-img, (3, 3), (1, 1), (1, 1))


def _soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def soft_skeleton(probs, iterations):
    """Differentiable soft skeletonization for ``[B, 1, H, W]`` probabilities.

    Iterative erosion/opening residual accumulation, following the official
    clDice ``soft_skel`` construction (https://github.com/jocpae/clDice).
    ``iterations`` erosion steps fully skeletonize structures up to roughly
    ``2 * iterations`` pixels wide; ten iterations is an initial setting, not
    a guarantee of complete skeletonization for every vessel width -- verify
    on representative resized labels before topology experiments.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative, got {}'.format(iterations))
    img1 = _soft_open(probs)
    skel = F.relu(probs - img1)
    for _ in range(iterations):
        probs = _soft_erode(probs)
        img1 = _soft_open(probs)
        skel = skel + F.relu(probs - img1)
    return skel


def soft_cldice_loss(probs, target, iterations=10, eps=EPS):
    """Foreground soft-clDice topology term (clDice term only, no Dice).

    With soft skeletons ``S(p)`` and ``S(y)``, per image::

        tprec = (sum(S(p) * y) + eps) / (sum(S(p)) + eps)
        tsens = (sum(S(y) * p) + eps) / (sum(S(y)) + eps)
        cldice_i = 1 - 2 * tprec * tsens / (tprec + tsens + eps)

    The target skeleton is computed without autograd.  Empty-target samples
    contribute an explicit differentiable zero and the mean divides by the
    original batch size, so BCE/Dice retain their supervision (project
    choice).  The prediction path stays fully differentiable; no hard
    thresholding, NumPy, or argmax is involved.
    """
    b = probs.shape[0]
    p = probs.reshape(b, -1)
    y = target.reshape(b, -1)
    skel_p = soft_skeleton(probs, iterations)
    with torch.no_grad():
        skel_y = soft_skeleton(target.detach(), iterations)
    sp = skel_p.reshape(b, -1).sum(dim=1)
    sy = skel_y.reshape(b, -1).sum(dim=1)
    tprec = ((skel_p.reshape(b, -1) * y).sum(dim=1) + eps) / (sp + eps)
    tsens = ((skel_y.reshape(b, -1) * p).sum(dim=1) + eps) / (sy + eps)
    cldice = 1.0 - 2.0 * tprec * tsens / (tprec + tsens + eps)
    nonempty = y.sum(dim=1) > 0
    cldice = torch.where(nonempty, cldice, torch.zeros_like(cldice))
    return cldice.mean()


# ---------------------------------------------------------------------------
# Signed-distance boundary term
# ---------------------------------------------------------------------------

def signed_distance_map(binary_target):
    """Ground-truth signed distance map (Kervadec-style discrete convention).

    ``phi = EDT(1 - y) * (1 - y) - (EDT(y) - 1) * y``

    where ``EDT`` is the Euclidean distance transform in output-grid pixels
    (SciPy ``distance_transform_edt``, ground truth only).  Distances are
    positive outside vessels, nonpositive inside, and zero on the inner
    one-pixel boundary.  Maps keep pixel units: no absolute value,
    squaring, or per-image normalization, so boundary weights depend on
    resolution and loss scale.

    Degenerate masks (all-background or all-foreground) explicitly return a
    zero distance map -- the internal class interface is absent -- and such
    samples stay in the batch mean with BCE/Dice providing supervision.

    Accepts a torch tensor or ndarray shaped ``[H, W]``, ``[B, H, W]`` or
    ``[B, 1, H, W]`` and returns a float32 torch tensor with the same
    leading shape.  Runs on CPU (called from dataset target preparation
    after all spatial augmentation has finished).
    """
    from scipy.ndimage import distance_transform_edt  # lazy: boundary prep only

    was_4d = False
    if isinstance(binary_target, torch.Tensor):
        y = binary_target.detach().cpu().numpy()
    else:
        y = np.asarray(binary_target)
    if y.ndim == 4:
        if y.shape[1] != 1:
            raise ValueError('expected channel dim 1, got shape {}'.format(y.shape))
        y = y[:, 0]
        was_4d = True
    elif y.ndim != 2 and y.ndim != 3:
        raise ValueError('expected [H, W], [B, H, W] or [B, 1, H, W], got ndim {}'.format(y.ndim))
    was_2d = y.ndim == 2
    if was_2d:
        y = y[None]

    b, h, w = y.shape
    phi = np.zeros((b, h, w), dtype=np.float32)
    for i in range(b):
        m = y[i].astype(bool)
        if m.any() and not m.all():
            outside = distance_transform_edt(~m)  # EDT(1 - y): distance to nearest vessel
            inside = distance_transform_edt(m)    # EDT(y): distance to nearest background
            phi[i] = np.where(m, 1.0 - inside, outside).astype(np.float32)

    if was_2d:
        return torch.from_numpy(phi[0])
    if was_4d:
        return torch.from_numpy(phi[:, None])
    return torch.from_numpy(phi)


def boundary_loss(probs, distance_map):
    """Kervadec-style boundary term: per-image mean of ``p * phi``.

    ``boundary_i = mean(p_i * phi_i)``; ``L_boundary = mean_i(boundary_i)``.

    A signed boundary loss can be negative; its sign is not an error.
    Degenerate-mask samples carry an all-zero map and therefore contribute
    exactly zero while remaining in the batch mean.
    """
    n_pix = probs.shape[-1] * probs.shape[-2]
    per_image = (probs * distance_map).sum(dim=(1, 2, 3)) / n_pix
    return per_image.mean()


# ---------------------------------------------------------------------------
# Weighted wrapper
# ---------------------------------------------------------------------------

class SegmentationLoss(nn.Module):
    """Combination of the independent terms above.

    By default this is the historical fixed-weight combination: ``forward``
    returns ``(total, components)`` with a scalar differentiable total and a
    dict of detached scalar components for the *enabled* terms (unweighted
    values; ``self.weights`` holds the CLI weights so callers can report
    weighted contributions).  A zero weight means the component is not
    evaluated, including its target preparation.

    ``cldice_mode='adaptive'`` opts into the documented feedback rule in the
    module docstring: the clDice term is multiplied by ``cldice_w_eff`` (also
    returned as an extra ``components`` entry) instead of the fixed weight.
    Adaptive mode uses detached data only, adds no parameters, and requires a
    positive clDice weight.  ``fixed`` stays byte-identical to the historical
    outputs, including the disabled (weight-0) path.

    BCE-only configuration preserves the replaced ``BCEWithLogitsLoss()``
    operation and dtype behavior exactly (same op, plain mean, no casting),
    so numerical equivalence is testable.
    """

    def __init__(self, bce_weight=1.0, dice_weight=0.0, cldice_weight=0.0,
                 boundary_weight=0.0, cldice_iters=10, cldice_mode='fixed',
                 cldice_kappa=1.0, eps=EPS, debug=False):
        super().__init__()
        weights = {'bce': float(bce_weight), 'dice': float(dice_weight),
                   'cldice': float(cldice_weight), 'boundary': float(boundary_weight)}
        for name, value in weights.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError('loss weight {!r} must be finite and nonnegative, got {!r}'
                                 .format(name, value))
        if sum(weights.values()) <= 0:
            raise ValueError('at least one loss weight must be positive')
        geometric = weights['cldice'] > 0 or weights['boundary'] > 0
        if geometric and weights['bce'] <= 0 and weights['dice'] <= 0:
            raise ValueError('soft-clDice and boundary terms require a positive BCE or '
                             'Dice weight: topology-only and boundary-only training are '
                             'outside the scope of this implementation')
        cldice_iters = int(cldice_iters)
        if weights['cldice'] > 0 and cldice_iters <= 0:
            raise ValueError('loss_cldice_iters must be a positive integer when clDice '
                             'is enabled, got {}'.format(cldice_iters))
        cldice_mode, cldice_kappa = validate_cldice_options(
            cldice_mode, cldice_kappa, weights['cldice'])

        self.weights = weights
        self.cldice_iters = cldice_iters
        self.cldice_mode = cldice_mode
        self.cldice_kappa = cldice_kappa
        #: Non-persistent EMA state for adaptive mode: not a parameter and not
        #: part of state_dict, so checkpoint format and strict loading are
        #: unchanged.  ``None`` until the first adaptive forward.
        self.register_buffer('_cldice_similarity_ema', None, persistent=False)
        self.eps = eps
        #: optional nonfinite-input rejection for tests/debug validation
        self.debug = debug
        #: generic flag for the target-preparation path: boundary term only
        self.need_distance_map = weights['boundary'] > 0
        self._need_probs = any(weights[w] > 0 for w in ('dice', 'cldice', 'boundary'))

    def extra_repr(self):
        text = ('bce={}, dice={}, cldice={}, boundary={}, iters={}, eps={}'
                .format(self.weights['bce'], self.weights['dice'],
                        self.weights['cldice'], self.weights['boundary'],
                        self.cldice_iters, self.eps))
        if self.cldice_mode == 'adaptive':
            text += ', cldice_mode=adaptive, kappa={:g}, ema_alpha={:g}'.format(
                self.cldice_kappa, CLDICE_ADAPTIVE_EMA_ALPHA)
        return text

    @property
    def formula(self):
        """Human-readable resolved formula printed once at startup."""
        parts = []
        parts.append('{:g}*bce'.format(self.weights['bce']))
        if self.weights['dice'] > 0:
            parts.append('{:g}*dice'.format(self.weights['dice']))
        if self.weights['cldice'] > 0:
            detail = 'iters={}'.format(self.cldice_iters)
            if self.cldice_mode == 'adaptive':
                detail += ', adaptive kappa={:g}, ema_alpha={:g}'.format(
                    self.cldice_kappa, CLDICE_ADAPTIVE_EMA_ALPHA)
            parts.append('{:g}*cldice({})'.format(self.weights['cldice'], detail))
        if self.weights['boundary'] > 0:
            parts.append('{:g}*boundary'.format(self.weights['boundary']))
        return 'total = {}  (eps={:g})'.format(' + '.join(parts), self.eps)

    def _adaptive_cldice_weight(self, cldice_detached):
        """Update the detached topology-similarity EMA and return ``w_eff``.

        Rule (documented reconstruction, not DECL's exact rule)::

            S_batch = clamp(1 - clDice_batch, 0, 1)
            S_ema   = 0.9 * S_ema + 0.1 * S_batch
            w_eff   = clamp(w0 * (1 + kappa * (1 - S_ema)), 0, 2 * w0)

        The first call initializes the EMA from the batch value.  The EMA is
        updated only in training mode; evaluation forwards reuse the frozen
        state so reported/validation values remain deterministic.
        """
        similarity = (1.0 - cldice_detached).clamp(0.0, 1.0)
        ema = self._cldice_similarity_ema
        if ema is not None and ema.device != similarity.device:
            ema = ema.to(similarity.device)
            self._cldice_similarity_ema = ema
        if ema is None:
            ema = similarity.detach().clone()
            self._cldice_similarity_ema = ema
        elif self.training:
            ema.mul_(CLDICE_ADAPTIVE_EMA_ALPHA).add_(
                similarity, alpha=1.0 - CLDICE_ADAPTIVE_EMA_ALPHA)
        w0 = self.weights['cldice']
        w_eff = w0 * (1.0 + self.cldice_kappa * (1.0 - ema))
        return w_eff.clamp(min=0.0, max=2.0 * w0)

    def forward(self, logits, target, *, distance_map=None):
        if target.dim() == 3:  # [B, H, W] -> [B, 1, H, W], adapted once here
            target = target.unsqueeze(1)
        if logits.dim() != 4 or logits.size(1) != 1:
            raise ValueError('expected logits [B, 1, H, W], got shape {}'
                             .format(tuple(logits.shape)))
        if tuple(target.shape) != tuple(logits.shape):
            raise ValueError('target shape {} does not match logits shape {}'
                             .format(tuple(target.shape), tuple(logits.shape)))
        if not torch.is_floating_point(target):
            target = target.float()
        if self.debug:
            for name, t in (('logits', logits), ('target', target),
                            ('distance_map', distance_map)):
                if t is not None and not torch.isfinite(t).all():
                    raise ValueError('nonfinite values in {}'.format(name))

        components = {}

        # BCE: exactly the op performed by the replaced BCEWithLogitsLoss()
        # (raw logits, plain mean over all elements, original dtypes).
        bce = F.binary_cross_entropy_with_logits(logits, target)
        total = self.weights['bce'] * bce
        components['bce'] = bce.detach()

        if self._need_probs:
            y32 = target.to(torch.float32)
            check_binary_labels(y32)
            p32 = torch.sigmoid(logits.to(torch.float32))
            if self.weights['dice'] > 0:
                dice = soft_dice_loss(p32, y32, self.eps)
                total = total + self.weights['dice'] * dice
                components['dice'] = dice.detach()
            if self.weights['cldice'] > 0:
                cldice = soft_cldice_loss(p32, y32, self.cldice_iters, self.eps)
                if self.cldice_mode == 'adaptive':
                    # The feedback weight is computed from the detached batch
                    # value, so the clDice gradient path stays single and the
                    # EMA never receives gradients.
                    w_eff = self._adaptive_cldice_weight(cldice.detach())
                    total = total + w_eff * cldice
                    components['cldice'] = cldice.detach()
                    components['cldice_w_eff'] = w_eff.detach()
                else:
                    total = total + self.weights['cldice'] * cldice
                    components['cldice'] = cldice.detach()
            if self.weights['boundary'] > 0:
                if distance_map is None:
                    raise ValueError('boundary term enabled (--loss_boundary_weight > 0) '
                                     'but no distance map was provided')
                if distance_map.dim() == 3:  # [B, H, W] -> [B, 1, H, W]
                    distance_map = distance_map.unsqueeze(1)
                if tuple(distance_map.shape) != tuple(logits.shape):
                    raise ValueError('distance map shape {} does not match logits shape {}'
                                     .format(tuple(distance_map.shape), tuple(logits.shape)))
                bnd = boundary_loss(p32, distance_map.to(torch.float32))
                total = total + self.weights['boundary'] * bnd
                components['boundary'] = bnd.detach()

        return total, components


def build_segmentation_loss(args):
    """Build the composable criterion from parsed arguments.

    Reads ``--loss_*`` settings with :data:`LOSS_DEFAULTS` fallbacks so old
    configs (missing keys) resolve to the documented defaults (clDice mode
    ``fixed``, kappa ``1.0``).  Validation happens once, here: weights finite,
    nonnegative, at least one positive; BCE or Dice positive when a geometric
    term is enabled; positive integer iteration count when clDice is active;
    valid clDice mode and kappa, with adaptive requiring a positive clDice
    weight.
    """
    cfg = {key: getattr(args, key, default) for key, default in LOSS_DEFAULTS.items()}
    return SegmentationLoss(
        bce_weight=cfg['loss_bce_weight'],
        dice_weight=cfg['loss_dice_weight'],
        cldice_weight=cfg['loss_cldice_weight'],
        boundary_weight=cfg['loss_boundary_weight'],
        cldice_iters=cfg['loss_cldice_iters'],
        cldice_mode=cfg['loss_cldice_mode'],
        cldice_kappa=cfg['loss_cldice_kappa'])
