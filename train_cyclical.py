import sys, json, os, argparse, math, copy, random, shutil
from shutil import copyfile, rmtree
import os.path as osp
from datetime import datetime
import operator
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from models.get_model import (
    get_arch, get_arch_options, validate_cross_stage_bridge,
    validate_structural_saliency, validate_u2_arch, validate_cross_gate_fusion,
    validate_sarf_fusion, validate_proto_gate, validate_dwt_fusion,
    validate_spectral_gate, validate_msfpm_lite, validate_dsea_fusion,
    validate_param_budget, format_param_budget,
)

from utils.get_loaders import get_train_val_loaders
from utils.evaluation import evaluate, ewma
from utils.model_saving_loading import save_model, str2bool, load_model
from utils.reproducibility import set_seeds
from utils.checkpoint_selection import parse_metric_policy, compare_checkpoint
from utils.structural_saliency import StructuralSaliencyTarget

from segmentation_losses import build_segmentation_loss, validate_cldice_options

from torch.optim.lr_scheduler import CosineAnnealingLR

from utils.schedulers import (DampedCosineLRSchedule, DampedCosineError,
                              validate_damped_cosine_config,
                              damped_cosine_schedule_max)

# argument parsing
parser = argparse.ArgumentParser()
# as seen here: https://stackoverflow.com/a/15460288/3208255
# parser.add_argument('--layers',  nargs='+', type=int, help='unet configuration (depth/filters)')
# annoyingly, this does not get on well with guild.ai, so we need to reverse to this one:

parser.add_argument('--csv_train', type=str, default='data/DRIVE/train.csv', help='path to training data csv')
parser.add_argument('--model_name', type=str, default='wnet', help='architecture')
parser.add_argument('--u2_arch', choices=['unet', 'fr_multi'], default='unet',
                    help='second-stage architecture: original Little U-Net or full-resolution multi-resolution U2')
parser.add_argument('--fr_u2_base_channels', type=int, default=8,
                    help='base channel width of FR-U2')
parser.add_argument('--fr_u2_dilations', type=str, default='1,2,4,2,1',
                    help='ordered dilation schedule for FR-U2 multi-resolution interaction stages')
parser.add_argument('--fr_lite', action='store_true',
                    help='use the lightweight full-resolution multi-resolution U2; implies --u2_arch fr_multi')
parser.add_argument('--batch_size', type=int, default=4, help='batch Size')
parser.add_argument('--grad_acc_steps', type=int, default=0, help='gradient accumulation steps (0)')
parser.add_argument('--min_lr', type=float, default=1e-8, help='learning rate')
parser.add_argument('--max_lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--cycle_lens', type=str, default='20/50', help='cycling config (nr cycles/cycle len')
parser.add_argument('--metric', type=str, default='auc', help='which metric to use for monitoring progress (tr_auc/auc/loss/dice)')
parser.add_argument('--epoch_checkpointing_from', type=int, default=0,
                    help='start epoch-level checkpointing at this 1-based cycle; 0 keeps cycle-level checkpointing')
parser.add_argument('--metric_tolerances', type=str, default=None, help='optional comma-separated metric=value absolute tolerances')
parser.add_argument('--im_size', help='delimited list input, could be 600,400', type=str, default='512')
parser.add_argument('--in_c', type=int, default=3, help='channels in input images')
parser.add_argument('--do_not_save', type=str2bool, nargs='?', const=True, default=False, help='avoid saving anything')
parser.add_argument('--save_path', type=str, default='date_time', help='path to save model (defaults to date/time')
# these three are for training with pseudo-segmentations
# e.g. --csv_test data/DRIVE/test.csv --path_test_preds results/DRIVE/experiments/wnet_drive
# e.g. --csv_test data/LES_AV/test_all.csv --path_test_preds results/LES_AV/experiments/wnet_drive
parser.add_argument('--csv_test', type=str, default=None, help='path to test data csv (for using pseudo labels)')
parser.add_argument('--path_test_preds', type=str, default=None, help='path to test predictions (for using pseudo labels)')
parser.add_argument('--checkpoint_folder', type=str, default=None, help='path to model to start training (with pseudo labels now)')
parser.add_argument('--num_workers', type=int, default=0, help='number of parallel (multiprocessing) workers to launch for data loading tasks (handled by pytorch) [default: %(default)s]')
parser.add_argument('--device', type=str, default='cpu', help='where to run the training code (e.g. "cpu" or "cuda:0") [default: %(default)s]')
parser.add_argument('--seed', type=int, default=0, help='seed')
# FreeSDG-style Frequency-Mixed Augmentation (FMAug); see utils/freesdg_aug.py
parser.add_argument('--freesdg', action='store_true', help='enable FreeSDG FMAug training-time augmentation (dataset-side)')
parser.add_argument('--freesdg_raw_prob', type=float, default=0.0, help='probability of feeding the raw image instead of the FMAug view during training')
parser.add_argument('--freesdg_test_input', type=str, default='raw', choices=['raw', 'anchor'], help='validation/inference input policy')
parser.add_argument('--freesdg_anchor_w', type=int, default=27, help='anchor HFC Gaussian kernel width')
parser.add_argument('--freesdg_anchor_sigma', type=float, default=9, help='anchor HFC Gaussian sigma')
parser.add_argument('--freesdg_ratio', type=float, default=4.0, help='HFC residual amplification ratio (bank and anchor)')
parser.add_argument('--freesdg_mixup_size', type=int, default=-1, help='FMAug rectangle size: -1 random (repo policy) or >0 fixed square; 0 is invalid')
parser.add_argument('--freesdg_mix_policy', type=str, default='repo', choices=['repo', 'paper'], help='FMAug rectangle sampling policy')
parser.add_argument('--freesdg_seed', type=int, default=0, help='dedicated seed for the isolated FMAug RNG stream')
# Diagnostic-stage selectors (defaults preserve existing behavior)
parser.add_argument('--freesdg_aug_mode', type=str, default='fmaug', choices=['fmaug', 'fixed_hfc', 'random_hfc', 'raffe_filter', 'raffe_smooth_mix'], help='training augmentation mode: full FreeSDG FMAug, deterministic fixed anchor HFC, single random bank HFC view, official RaffeSDG random frequency filtering, or RaffeSDG smooth blending')
parser.add_argument('--freesdg_lwnet_aug_profile', type=str, default='original', choices=['original', 'flips_only'], help='LwNet augmentation applied after the frequency transform: original pipeline or flips only (diagnostic)')
parser.add_argument(
    '--freesdg_disable_aug_color_jitter', action='store_true',
    help=('disable post-frequency ColorJitter only for non-raw '
          'FreeSDG/RAFFE training samples; raw samples retain the full '
          'original LwNet augmentation pipeline'))
# Optional RaffeSDG-derived structural-saliency self-supervision.
parser.add_argument('--structural_saliency', action='store_true', help='enable RaffeSDG-derived structural-saliency self-supervision')
parser.add_argument('--structural_saliency_weight', type=float, default=1.0, help='weight of the structural-saliency reconstruction MSE')
parser.add_argument('--structural_saliency_kernel', type=int, default=27, help='Gaussian kernel width used to construct the structural-saliency target')
parser.add_argument('--structural_saliency_sigma', type=float, default=9.0, help='Gaussian sigma used to construct the structural-saliency target')
parser.add_argument('--structural_saliency_ratio', type=float, default=4.0, help='amplification factor applied to the Gaussian high-frequency residual')
# Composable segmentation losses (independent of FreeSDG/augmentation):
# total = w_bce*bce + w_dice*dice + w_cldice*cldice + w_boundary*boundary
parser.add_argument('--loss_bce_weight', type=float, default=1.0, help='weight of the BCE term (the existing baseline term)')
parser.add_argument('--loss_dice_weight', type=float, default=0.0, help='weight of the foreground soft Dice term')
parser.add_argument('--loss_cldice_weight', type=float, default=0.0, help='weight of the foreground soft-clDice topology term')
parser.add_argument('--loss_boundary_weight', type=float, default=0.0, help='weight of the signed-distance boundary term (distances in pixels: resolution/scale dependent, pilot at 0.01)')
parser.add_argument('--loss_cldice_iters', type=int, default=10, help='soft-skeleton erosion iterations for the clDice term')
parser.add_argument('--loss_cldice_mode', type=str, default='fixed', choices=['fixed', 'adaptive'],
                    help="clDice weight mode: 'fixed' (default, historical behavior) or 'adaptive' "
                         '(third-party-inspired reconstruction: detached topology-similarity EMA feedback; '
                         "DECL's exact rule not in hand; requires --loss_cldice_weight > 0)")
parser.add_argument('--loss_cldice_kappa', type=float, default=1.0,
                    help='adaptive clDice modulation strength (finite, >= 0): '
                         'w_eff = clamp(w_cldice * (1 + kappa * (1 - S_ema)), 0, 2 * w_cldice); '
                         'kappa=0 reproduces fixed values')
# Learning-rate schedule selection. Defaults preserve the original CosineAnnealingLR behavior.
parser.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'damped_cosine'],
                    help="learning-rate schedule: 'cosine' (original CosineAnnealingLR behavior, default) "
                         "or 'damped_cosine' (decaying full-cosine oscillation)")
parser.add_argument('--dc_alpha', type=float, default=3.0,
                    help='damped_cosine: envelope decay strength; must be > -1 '
                         '(negative values in (-1, 0) inflate the lr peaks above max_lr over training)')
parser.add_argument('--dc_inflate_max_lr', type=float, default=0.1,
                    help='damped_cosine: hard cap on the lr for inflation mode (alpha < 0); '
                         'the growing envelope is clamped so lr never exceeds this. '
                         'Must be > max_lr. No effect for alpha >= 0 [default: %(default)s]')
parser.add_argument('--dc_show_max_lr', action='store_true',
                    help='query mode: print the highest lr the run will ever hit with these settings '
                         '(and at which cycle/epoch/update), then exit without training')
parser.add_argument('--dc_d', type=float, default=0.95, help='damped_cosine: oscillation depth in [0, 1]')
parser.add_argument('--dc_period', type=int, default=0,
                    help='damped_cosine: oscillation period in optimizer updates '
                         '(0 = automatic: 2 x cycle_len x updates/epoch, matching the original scheduler oscillation)')


def validate_freesdg_args(args):
    if args.freesdg_disable_aug_color_jitter and not args.freesdg:
        parser.error('--freesdg_disable_aug_color_jitter requires --freesdg')
    if (args.freesdg_disable_aug_color_jitter
            and args.freesdg_lwnet_aug_profile == 'flips_only'):
        parser.error('--freesdg_disable_aug_color_jitter cannot combine with '
                     '--freesdg_lwnet_aug_profile flips_only')


def write_training_config(args, config_file_path):
    with open(config_file_path, 'w') as f:
        json.dump(vars(args), f, indent=2)


def format_fr_u2_dilations(dilations):
    return '[{}]'.format(','.join(str(d) for d in dilations))


def resolve_arch_args(args):
    """Canonicalize architecture flags before config serialization."""
    if args.fr_lite:
        args.u2_arch = 'fr_multi'

    args.u2_arch, args.fr_u2_base_channels, args.fr_u2_dilations = validate_u2_arch(
        args.u2_arch,
        args.fr_u2_base_channels,
        args.fr_u2_dilations,
        args.model_name,
        args.cross_stage_bridge,
        fr_lite=args.fr_lite,
    )
    return args


# Zero-initialized gated cross-stage decoder bridges (A1)
parser.add_argument('--cross_stage_bridge', choices=['none', 'scalar', 'channel'], default='none',
                    help='U1-decoder to U2-decoder gated residual bridge type')
parser.add_argument('--cross_stage_bridge_scales', type=str, default='all',
                    help='all or a comma-separated subset of quarter,half,full')
parser.add_argument('--cross_stage_bridge_init', type=float, default=0.0,
                    help='initial raw bridge gate value; A1 default is exactly 0.0')

# Opt-in U1-to-U2 half-scale cross-gated fusion (FDPR C3-corrected prose form).
# 'literal' is the labeled degenerate CFF-literal comparator, never the headline.
parser.add_argument('--cross_gate_fusion', choices=['none', 'corrected', 'plain', 'literal'],
                    default='none',
                    help='U1->U2 half-scale fusion variant: corrected (C3-corrected), '
                         'plain (matched-budget control), or literal (CFF-literal comparator)')

# Opt-in U1-to-U2 half-scale SARF-style complementary gated fusion (ticket 31).
# Mutually exclusive with --cross_gate_fusion at the same bridge.
parser.add_argument('--sarf_fusion', choices=['none', 'corrected', 'plain'],
                    default='none',
                    help='U1->U2 half-scale SARF-style fusion variant: corrected '
                         '(complementary gates) or plain (matched-budget control)')

# Opt-in U2 decoder prototype channel gate (FDPR C2-corrected prose intent).
# 'se' is the amplification-only control proxy; 'plain' is the matched conv control.
parser.add_argument('--proto_gate', choices=['none', 'corrected', 'se', 'plain'],
                    default='none',
                    help='U2 decoder prototype gate variant: corrected (C2-corrected, gain 0..2), '
                         'se (amplification-only control, gain 1..2), or plain (matched conv control)')

# Opt-in U2 encoder bottleneck Haar-DWT split/fuse (FDPR pillar-2 main idea,
# risk-controlled single-stage form; not FDPR's dual-branch encoder).
parser.add_argument('--dwt_fusion', choices=['none', 'dwt', 'plain'],
                    default='none',
                    help='U2 bottleneck Haar-DWT variant: dwt (headline split/fuse) or '
                         'plain (matched-parameter concat control)')

# Opt-in zero-initialized residual spectral gate at the U2 encoder bottleneck.
parser.add_argument('--spectral_gate', choices=['none', 'fft', 'gap', 'phase'], default='none',
                    help='U2-bottleneck spectral-gate adapter variant; none keeps the baseline path')

# Opt-in multi-scale dilated + magnitude-gated spectral block at the same U2
# bottleneck seam; mutually exclusive with --spectral_gate.
parser.add_argument('--msfpm_lite', choices=['none', 'fft', 'plain'], default='none',
                    help='U2-bottleneck MSFPM-lite variant; none keeps the baseline path')

# Opt-in corrected DSEA-derived / iAFF-family two-input fusion at the
# U1->U2 half-scale decoder bridge.
parser.add_argument('--dsea_fusion', choices=['none', 'corrected', 'plain'], default='none',
                    help='half-scale U1/U2 cross-gated fusion variant; none keeps the baseline path')


def compare_op(metric):
    '''
    This should return an operator that given a, b returns True if a is better than b
    Also, let us return which is an appropriately terrible initial value for such metric
    '''
    if metric == 'auc':
        return operator.gt, 0
    elif metric == 'tr_auc':
        return operator.gt, 0
    elif metric == 'dice':
        return operator.gt, 0
    elif metric == 'loss':
        return operator.lt, np.inf
    else:
        raise NotImplementedError

def reduce_lr(optimizer, epoch, factor=0.1, verbose=True):
    for i, param_group in enumerate(optimizer.param_groups):
        old_lr = float(param_group['lr'])
        new_lr = old_lr * factor
        param_group['lr'] = new_lr
        if verbose:
            print('Epoch {:5d}: reducing learning rate'
                  ' of group {} to {:.4e}.'.format(epoch, i, new_lr))

def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

def is_damped(scheduler):
    return getattr(scheduler, 'kind', 'cosine') == 'damped_cosine'

def resolve_optimizer_budget(loader_len, grad_acc_steps, cycle_lens, dc_period):
    """Resolve optimizer-update budget shared by the query and training paths.

    Under the corrected accumulation semantics (ticket 53 fix 1) one epoch
    performs one optimizer update per complete group of (grad_acc_steps + 1)
    microbatches plus one flush update when the epoch ends mid-group, i.e.
    ``updates_per_epoch = ceil(loader_len / (grad_acc_steps + 1))``. The LR
    schedule advances once per such real optimizer update.
    Period 0 selects the automatic 2 x cycle_lens[0] x updates_per_epoch
    oscillation.
    """
    updates_per_epoch = math.ceil(loader_len / (grad_acc_steps + 1))
    total_updates = updates_per_epoch * sum(cycle_lens)
    period = dc_period if dc_period != 0 else 2 * cycle_lens[0] * updates_per_epoch
    return updates_per_epoch, total_updates, period

def format_loss_components(split, comps, criterion, extra_weights=None):
    # One line of unweighted values, CLI weights, and weighted contributions;
    # disabled terms are simply absent from comps.
    weights = dict(getattr(criterion, 'weights', {}))
    if extra_weights:
        weights.update(extra_weights)
    parts = []
    for name, value in comps.items():
        w = weights.get(name)
        if w is None:
            parts.append('{:s}={:.4f}'.format(name, value))
        else:
            parts.append('{:s}={:.4f} (w={:g} -> {:.4f})'.format(name, value, w, w * value))
    return '{} loss components: {}'.format(split, ' | '.join(parts))


def format_metric_transition(previous, candidate):
    """Format two metrics precisely enough to show where they diverge."""
    previous_text = '{:.16f}'.format(float(previous))
    candidate_text = '{:.16f}'.format(float(candidate))
    previous_decimals = previous_text.split('.')[1]
    candidate_decimals = candidate_text.split('.')[1]
    shared = 0
    for left, right in zip(previous_decimals, candidate_decimals):
        if left != right:
            break
        shared += 1
    precision = min(shared + 2, 16)
    template = '{:.' + str(precision) + 'f}'
    return template.format(float(previous)), template.format(float(candidate))

def run_one_epoch(loader, model, criterion, optimizer=None, scheduler=None,
        grad_acc_steps=0, assess=False, structural_target_builder=None,
        structural_saliency_weight=0.0):
    # Preserve the actual model device (including the selected GPU index,
    # e.g. cuda:1) instead of collapsing every CUDA model to the current
    # device. All supervised tensors below are moved to this same device.
    device = next(model.parameters()).device
    train = optimizer is not None  # if we are in training mode there will be an optimizer and train=True here

    # if train:
    #     model.train()
    # else:
    #     model.eval()

    model.train() if train else model.eval()
    # Keep the criterion in the same mode (ticket 33): the adaptive clDice
    # weight advances its EMA only in training mode, so validation forwards
    # must not contaminate it. Fixed-weight behavior is unaffected.
    criterion.train() if train else criterion.eval()

    if assess: logits_all, labels_all = [], []
    n_elems, running_loss, tr_lr = 0, 0, 0
    # Detached component sums kept as device tensors; they are transferred to
    # Python floats once per epoch (no per-batch GPU synchronization).
    comp_running = {}
    # Ticket 53 fix 1: microbatches accumulate in complete groups of
    # (grad_acc_steps + 1); exactly one optimizer (and scheduler) step per
    # complete group. Each microbatch is scaled by 1/group, so a partial
    # group flushed at epoch end contributes exactly its fraction
    # (m/group) of a full group's loss and no gradients survive the epoch
    # boundary. grad_acc_steps=0 keeps the historical step-every-batch path.
    group_size = grad_acc_steps + 1
    pending = 0

    for i_batch, batch in enumerate(loader):
        inputs = batch[0]
        labels = batch[1]
        offset = 2
        distance_maps = None
        structural_reference = None
        structural_mask = None
        if getattr(criterion, 'need_distance_map', False):
            distance_maps = batch[offset]
            offset += 1
        if train and structural_target_builder is not None:
            structural_reference = batch[offset]
            structural_mask = batch[offset + 1]
            offset += 2
        if offset != len(batch):
            raise RuntimeError('unexpected batch length {} (expected {})'.format(len(batch), offset))

        inputs = inputs.to(device)
        labels = labels.to(device)
        if distance_maps is not None:
            distance_maps = distance_maps.to(device)
        if structural_reference is not None:
            structural_reference = structural_reference.to(device)
            structural_mask = structural_mask.to(device)

        logits = model(inputs)
        components = None
        saliency_prediction = None
        if isinstance(logits, tuple): # wnet
            if train and structural_target_builder is not None:
                if len(logits) != 3:
                    raise RuntimeError('structural saliency training expected a 3-tuple (x1, x2, saliency), got length {}'.format(len(logits)))
                logits_aux, logits, saliency_prediction = logits
            else:
                logits_aux, logits = logits
            if model.n_classes == 1: # SegmentationLoss (same criterion on each head)
                tgt = labels.unsqueeze(dim=1).float()
                loss_aux, comps_aux = criterion(logits_aux, tgt, distance_map=distance_maps)
                loss, comps_main = criterion(logits, tgt, distance_map=distance_maps)
                loss = loss_aux + loss
                # aggregate reported components with the same (unit) head weights
                # so their weighted sum matches the total
                components = {k: comps_aux[k] + comps_main[k] for k in comps_main}
            else: # CrossEntropyLoss()
                loss_aux = criterion(logits_aux, labels)
                loss = loss_aux + criterion(logits, labels)
        else: # not wnet
            if model.n_classes == 1:
                loss, components = criterion(logits, labels.unsqueeze(dim=1).float(), distance_map=distance_maps)  # SegmentationLoss
            else:
                loss = criterion(logits, labels)  # CrossEntropyLoss()

        if saliency_prediction is not None:
            with torch.no_grad():
                saliency_target = structural_target_builder(
                    structural_reference, structural_mask)
            if saliency_prediction.shape != saliency_target.shape:
                raise RuntimeError('saliency prediction shape {} != target shape {}'.format(
                    tuple(saliency_prediction.shape), tuple(saliency_target.shape)))
            if not torch.isfinite(saliency_prediction).all():
                raise RuntimeError('nonfinite saliency prediction')
            if not torch.isfinite(saliency_target).all():
                raise RuntimeError('nonfinite saliency target')
            saliency_loss = F.mse_loss(saliency_prediction, saliency_target, reduction='mean')
            loss = loss + structural_saliency_weight * saliency_loss
            if components is None:
                components = {}
            components['structural_saliency'] = saliency_loss.detach()

        # if train:  # only in training mode
        #     optimizer.zero_grad()
        #     loss.backward()
        #     optimizer.step()
        #     scheduler.step()

        if train:  # only in training mode
            (loss / group_size).backward() # for grad_acc_steps=0, this is just loss
            tr_lr = get_lr(optimizer)
            pending += 1
            if pending == group_size:  # for grad_acc_steps=0, this is every batch
                optimizer.step()
                # exactly one scheduler step per real optimizer update
                scheduler.step()
                optimizer.zero_grad()
                pending = 0
        if assess:
            logits_all.extend(logits.detach())
            labels_all.extend(labels.detach())

        # Compute running loss
        running_loss += loss.item() * inputs.size(0)
        n_elems += inputs.size(0)
        run_loss = running_loss / n_elems
        if components is not None:
            for k, v in components.items():
                comp_running[k] = comp_running.get(k, 0.0) + v * inputs.size(0)

    if train and pending:
        # Epoch ended mid-group: flush the partial group (its gradients are
        # already scaled by 1/group_size, i.e. by exactly its fraction of a
        # full group) so no gradients survive the epoch boundary.
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        pending = 0

    comp_means = None
    if comp_running:
        comp_means = {k: (v / n_elems).item() for k, v in comp_running.items()}

    if assess: return logits_all, labels_all, run_loss, tr_lr, comp_means
    return None, None, run_loss, tr_lr, comp_means

def train_one_cycle(train_loader, model, criterion, optimizer=None, scheduler=None, grad_acc_steps=0,
                    cycle=0, epoch_checkpointing_from=0, epoch_callback=None,
                    structural_target_builder=None, structural_saliency_weight=0.0):

    model.train()
    optimizer.zero_grad()
    cycle_len = scheduler.cycle_lens[cycle]

    deferred_assessment = None

    with tqdm(range(cycle_len)) as t:
        for epoch in t:
            is_cycle_end = epoch == cycle_len - 1
            epoch_mode = epoch_checkpointing_from > 0 and cycle + 1 >= epoch_checkpointing_from
            assess = epoch_mode or is_cycle_end
            tr_logits, tr_labels, tr_loss, tr_lr, tr_comps = run_one_epoch(train_loader, model, criterion, optimizer=optimizer,
                                                          scheduler=scheduler, grad_acc_steps=grad_acc_steps, assess=assess,
                                                          structural_target_builder=structural_target_builder,
                                                          structural_saliency_weight=structural_saliency_weight)
            t.set_postfix(tr_loss_lr="{:.4f}/{:.6f}".format(float(tr_loss), tr_lr))
            if assess and epoch_callback is not None:
                assessment = (tr_logits, tr_labels, tr_loss, tr_comps, cycle + 1, epoch + 1, is_cycle_end)
                if not epoch_mode:
                    deferred_assessment = assessment
                else:
                    epoch_callback(*assessment, t.write)

    if deferred_assessment is not None and epoch_callback is not None:
        epoch_callback(*deferred_assessment, print)

    return tr_logits, tr_labels, tr_loss, tr_comps

def train_model(model, optimizer, criterion, train_loader, val_loader, scheduler, grad_acc_steps, metric, exp_path,
                epoch_checkpointing_from=0, metric_tolerances=None, do_not_save=False,
                structural_target_builder=None, structural_saliency_weight=0.0):

    # Validation-checkpoint selection policy (frozen; decision D033):
    # checkpoint selection below uses unmasked validation metrics
    # (evaluate(vl_logits, vl_labels, ...) on resized tensors at threshold
    # 0.5, no TTA), while final scoring uses the masked protocol (FOV-masked,
    # restored outputs, source-calibrated threshold). This asymmetry is
    # INTENDED and frozen for comparability with all recorded runs: switching
    # validation scoring to the masked protocol would change which epochs are
    # selected and silently alter the selection protocol relative to every
    # recorded run. A masked-validation variant may only enter as a
    # separately labeled protocol experiment.

    n_cycles = len(scheduler.cycle_lens)
    policy = parse_metric_policy(metric, metric_tolerances)
    order = policy['metric_order']
    tolerances = policy['metric_tolerances']
    incumbent = None
    selection_stats = None
    max_validation_auc_seen = None
    global_epoch = 0
    completed_epochs = 0
    history_path = osp.join(exp_path, 'checkpoint_history.jsonl') if exp_path and not do_not_save else None
    # Display-only weight for the training-only structural-saliency component.
    extra_weights = {'structural_saliency': structural_saliency_weight} if structural_saliency_weight > 0 else None

    def rng_state():
        return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

    def restore_rng(state):
        random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
        if state[3] is not None:
            torch.cuda.set_rng_state_all(state[3])

    def assess_and_select(tr_logits, tr_labels, tr_loss, tr_comps, cycle, epoch_in_cycle,
                          is_cycle_end, progress_write=print):
        nonlocal incumbent, selection_stats, max_validation_auc_seen, global_epoch
        tr_auc, tr_dice = evaluate(tr_logits, tr_labels, model.n_classes)
        del tr_logits, tr_labels
        state = None if is_cycle_end else rng_state()
        was_training = model.training
        try:
            with torch.no_grad():
                vl_logits, vl_labels, vl_loss, _, vl_comps = run_one_epoch(val_loader, model, criterion, assess=True)
                vl_auc, vl_dice = evaluate(vl_logits, vl_labels, model.n_classes)
                del vl_logits, vl_labels
        finally:
            model.train(was_training)
            if state is not None:
                restore_rng(state)
        current = {'auc': float(vl_auc), 'dice': float(vl_dice), 'loss': float(vl_loss), 'tr_auc': float(tr_auc)}
        max_validation_auc_seen = current['auc'] if max_validation_auc_seen is None else max(max_validation_auc_seen, current['auc'])
        selected, reason, details = compare_checkpoint(current, incumbent, order, tolerances)
        gate_summary = None
        if hasattr(model, 'bridge_gate_summary'):
            gate_summary = model.bridge_gate_summary()
        record = {'cycle': cycle, 'epoch_in_cycle': epoch_in_cycle, 'global_epoch': global_epoch,
                  'metrics': current, 'incumbent_metrics': incumbent, 'comparison_reason': reason,
                  'selected': selected, 'saved': False}
        if gate_summary:
            record['bridge_gates'] = gate_summary
        if selected:
            if epoch_checkpointing_from > 0 and cycle + 1 >= epoch_checkpointing_from:
                progress_write('------------------------- Epoch {} -------------------------'.format(global_epoch))
            if gate_summary:
                progress_write('Bridge gates: {}'.format(gate_summary))
            progress_write('Train/Val Loss: {:.4f}/{:.4f} -- Train/Val AUC: {:.4f}/{:.4f} -- Train/Val DICE: {:.4f}/{:.4f} -- LR={:.6f}'.format(
                tr_loss, vl_loss, tr_auc, vl_auc, tr_dice, vl_dice, get_lr(optimizer)).rstrip('0'))
            if tr_comps: progress_write(format_loss_components('Train', tr_comps, criterion, extra_weights=extra_weights))
            if vl_comps: progress_write(format_loss_components('Val', vl_comps, criterion))
            previous = incumbent
            incumbent = current.copy()
            selection_stats = {'selection_policy_version': 1, 'epoch_checkpointing_from': epoch_checkpointing_from,
                'metric_order': order, 'metric_tolerances': tolerances, 'selected_metrics': incumbent,
                'best_cycle': cycle, 'best_epoch_in_cycle': epoch_in_cycle, 'best_global_epoch': global_epoch,
                'selection_reason': reason, 'max_validation_auc_seen': max_validation_auc_seen}
            if gate_summary:
                selection_stats['bridge_gates'] = gate_summary
            if previous is None:
                progress_write('Best checkpoint initialized: {}={:.8f} (cycle {}, epoch {}, global epoch {})'.format(
                    reason if reason in current else order[0], current[reason] if reason in current else current[order[0]],
                    cycle, epoch_in_cycle, global_epoch))
            else:
                previous_metric, candidate_metric = format_metric_transition(
                    previous.get(reason, float('nan')), current.get(reason, float('nan')))
                progress_write('Best {} attained: incumbent={} -> candidate={} (cycle {}, epoch {}, global epoch {})'.format(
                    reason, previous_metric, candidate_metric,
                    cycle, epoch_in_cycle, global_epoch))
            if exp_path and not do_not_save:
                progress_write('-------------------------  Checkpointing  -------------------------')
                save_model(exp_path, model, optimizer, stats=selection_stats)
                record['saved'] = True
        if history_path:
            with open(history_path, 'a') as history:
                history.write(json.dumps(record) + '\n')
        return current

    for cycle in range(n_cycles):
        print('Cycle {:d}/{:d}'.format(cycle+1, n_cycles))
        cycle_start = completed_epochs
        def callback(*args):
            nonlocal global_epoch
            global_epoch = cycle_start + args[5]
            return assess_and_select(*args)
        train_one_cycle(train_loader, model, criterion, optimizer, scheduler, grad_acc_steps, cycle,
                        epoch_checkpointing_from=epoch_checkpointing_from, epoch_callback=callback,
                        structural_target_builder=structural_target_builder,
                        structural_saliency_weight=structural_saliency_weight)
        completed_epochs += scheduler.cycle_lens[cycle]
        print('-' * shutil.get_terminal_size(fallback=(80, 24)).columns)

    del model
    torch.cuda.empty_cache()
    if selection_stats is None:
        return {'val_auc': None, 'val_dice': None, 'val_loss': None, 'best_cycle': 0,
                'best_epoch_in_cycle': 0, 'best_global_epoch': 0, 'selected_metrics': None}
    return {'val_auc': selection_stats['selected_metrics'].get('auc'),
            'val_dice': selection_stats['selected_metrics'].get('dice'),
            'val_loss': selection_stats['selected_metrics'].get('loss'),
            'best_cycle': selection_stats['best_cycle'], 'best_epoch_in_cycle': selection_stats['best_epoch_in_cycle'],
            'best_global_epoch': selection_stats['best_global_epoch'], 'selected_metrics': selection_stats['selected_metrics']}

if __name__ == '__main__':
    '''
    Example:
    python train_cyclical.py --csv_train data/DRIVE/train.csv --save_path unet_DRIVE
    '''

    args = parser.parse_args()

    try:
        selection_policy = parse_metric_policy(args.metric, args.metric_tolerances)
    except ValueError as e:
        parser.error(str(e))

    try:
        resolve_arch_args(args)
    except ValueError as e:
        parser.error(str(e))
    args.metric = selection_policy['metric']
    args.metric_order = selection_policy['metric_order']
    args.resolved_metric_tolerances = selection_policy['metric_tolerances']

    # Validate mutually dependent augmentation options before training.
    validate_freesdg_args(args)
    if args.freesdg:
        if not (0.0 <= args.freesdg_raw_prob <= 1.0):
            sys.exit('--freesdg_raw_prob must be within [0, 1]')
        if args.freesdg_mixup_size == 0 or args.freesdg_mixup_size < -1:
            sys.exit('--freesdg_mixup_size must be -1 (random) or > 0 (fixed square); 0 is not a valid mode')

    # clDice weighting mode (ticket 33): fail before any experiment directory,
    # data loader, or model work. Old configs have no mode key and resolve to
    # the fixed historical behavior in build_segmentation_loss().
    try:
        args.loss_cldice_mode, args.loss_cldice_kappa = validate_cldice_options(
            args.loss_cldice_mode, args.loss_cldice_kappa, args.loss_cldice_weight)
    except ValueError as e:
        parser.error(str(e))

    # Cross-stage bridge validation/canonicalization (A1): canonical values are
    # what get serialized into config.cfg and passed to get_arch().
    try:
        args.cross_stage_bridge, args.cross_stage_bridge_scales, args.cross_stage_bridge_init = \
            validate_cross_stage_bridge(
                args.cross_stage_bridge, args.cross_stage_bridge_scales,
                args.cross_stage_bridge_init, args.model_name)
    except ValueError as e:
        parser.error(str(e))

    try:
        args.cross_gate_fusion = validate_cross_gate_fusion(
            args.cross_gate_fusion, args.model_name, args.u2_arch)
        args.sarf_fusion = validate_sarf_fusion(
            args.sarf_fusion, args.cross_gate_fusion, args.model_name, args.u2_arch)
        args.proto_gate = validate_proto_gate(
            args.proto_gate, args.model_name, args.u2_arch)
        args.dwt_fusion = validate_dwt_fusion(
            args.dwt_fusion, args.model_name, args.u2_arch)
        args.spectral_gate = validate_spectral_gate(
            args.spectral_gate, args.model_name, u2_arch=args.u2_arch, fr_lite=args.fr_lite)
        args.msfpm_lite = validate_msfpm_lite(
            args.msfpm_lite, args.model_name, spectral_gate=args.spectral_gate,
            u2_arch=args.u2_arch, fr_lite=args.fr_lite)
        args.dsea_fusion = validate_dsea_fusion(
            args.dsea_fusion, args.model_name, u2_arch=args.u2_arch, fr_lite=args.fr_lite)
    except ValueError as e:
        parser.error(str(e))

    # Fail fast on invalid/non-finite damped-cosine numbers before any model or
    # optimizer is created; the full T/P-dependent validation runs later.
    if args.scheduler == 'damped_cosine':
        try:
            validate_damped_cosine_config(1, 1, args.dc_alpha, args.dc_d,
                                          args.max_lr, args.min_lr,
                                          inflate_max_lr=args.dc_inflate_max_lr)
        except DampedCosineError as e:
            parser.error('invalid damped_cosine configuration: {}'.format(e))

    im_size_tmp = tuple([int(item) for item in args.im_size.split(',')])
    tg_size_tmp = (im_size_tmp[0], im_size_tmp[0]) if len(im_size_tmp) == 1 else tuple(im_size_tmp[:2])
    if args.freesdg and args.freesdg_mix_policy == 'paper' and tg_size_tmp != (512, 512):
        sys.exit('--freesdg_mix_policy paper requires 512x512 input (--im_size 512)')

    if args.freesdg:
        freesdg_cfg = {
            'enabled': True,
            'raw_prob': args.freesdg_raw_prob,
            'test_input': args.freesdg_test_input,
            'anchor_w': args.freesdg_anchor_w,
            'anchor_sigma': args.freesdg_anchor_sigma,
            'ratio': args.freesdg_ratio,
            'mixup_size': args.freesdg_mixup_size,
            'mix_policy': args.freesdg_mix_policy,
            'seed': args.freesdg_seed,
            'aug_mode': args.freesdg_aug_mode,
            'lwnet_aug_profile': args.freesdg_lwnet_aug_profile,
            'disable_aug_color_jitter': args.freesdg_disable_aug_color_jitter,
            'device': args.device,
        }
    else:
        freesdg_cfg = None

    if args.freesdg_disable_aug_color_jitter:
        print('* FreeSDG post-frequency transforms: raw=original, '
              'augmented=original_without_color_jitter')

    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("cuda is not currently available!")
        print('* Training on device {}'.format(args.device))
        device = torch.device(args.device)
    else:  #cpu
        device = torch.device(args.device)

    # reproducibility
    set_seeds(args.seed, args.device.startswith("cuda"))

    # gather parser parameters
    model_name = args.model_name
    max_lr, min_lr, bs, grad_acc_steps = args.max_lr, args.min_lr, args.batch_size, args.grad_acc_steps
    cycle_lens, metric = args.cycle_lens.split('/'), selection_policy['metric']
    cycle_lens = list(map(int, cycle_lens))

    if len(cycle_lens)==2: # handles option of specifying cycles as pair (n_cycles, cycle_len)
        cycle_lens = cycle_lens[0]*[cycle_lens[1]]
    if args.epoch_checkpointing_from < 0 or args.epoch_checkpointing_from > len(cycle_lens):
        parser.error('--epoch_checkpointing_from must be 0 or between 1 and the cycle count ({})'.format(len(cycle_lens)))

    im_size = tuple([int(item) for item in args.im_size.split(',')])
    if isinstance(im_size, tuple) and len(im_size)==1:
        tg_size = (im_size[0], im_size[0])
    elif isinstance(im_size, tuple) and len(im_size)==2:
        tg_size = (im_size[0], im_size[1])
    else:
        sys.exit('im_size should be a number or a tuple of two numbers')

    ### QUERY MODE: print the highest lr the planned run will hit, then exit.
    # The update count comes from the ACTUAL training loader (batch size and,
    # when pseudo-labels are used, the extended dataset), not the source CSV.
    # No experiment directory is created and no outputs are written.
    if args.dc_show_max_lr:
        if args.scheduler != 'damped_cosine':
            parser.error('--dc_show_max_lr reports a damped-cosine maximum and requires '
                         '--scheduler damped_cosine (got --scheduler {})'.format(args.scheduler))
        csv_train_q = args.csv_train
        csv_val_q = csv_train_q.replace('train', 'val')
        label_values_q = [0, 85, 170, 255] if 'av' in csv_train_q else [0, 255]
        train_loader_q, _ = get_train_val_loaders(
            csv_path_train=csv_train_q, csv_path_val=csv_val_q, batch_size=bs,
            tg_size=tg_size, label_values=label_values_q, num_workers=0,
            freesdg_cfg=freesdg_cfg,
            need_distance_map=('av' not in csv_train_q) and args.loss_boundary_weight > 0,
            need_structural_saliency=args.structural_saliency)
        if args.csv_test is not None:
            from utils.get_loaders import build_pseudo_dataset
            tr_im_list, tr_gt_list, tr_mask_list = build_pseudo_dataset(
                csv_train_q, args.csv_test, args.path_test_preds)
            train_loader_q.dataset.im_list = tr_im_list
            train_loader_q.dataset.gt_list = tr_gt_list
            train_loader_q.dataset.mask_list = tr_mask_list
        updates_per_epoch, total_updates, period = resolve_optimizer_budget(
            len(train_loader_q), grad_acc_steps, cycle_lens, args.dc_period)
        try:
            validate_damped_cosine_config(total_updates, period, args.dc_alpha, args.dc_d,
                                          max_lr, min_lr, inflate_max_lr=args.dc_inflate_max_lr)
        except DampedCosineError as e:
            sys.exit('invalid damped_cosine configuration: {}'.format(e))
        best_lr, best_t, ties = damped_cosine_schedule_max(
            total_updates, period, args.dc_alpha, args.dc_d, max_lr, min_lr,
            inflate_max_lr=args.dc_inflate_max_lr)
        global_epoch0 = best_t // updates_per_epoch  # 0-based global epoch
        rem, cycle, epoch_in_cycle = global_epoch0, len(cycle_lens), cycle_lens[-1]
        for c, clen in enumerate(cycle_lens, 1):
            if rem < clen:
                cycle, epoch_in_cycle = c, rem + 1
                break
            rem -= clen
        print('* damped_cosine over {} cycles x {} epochs ({} optimizer updates, {}/epoch, period {}):'.format(
            len(cycle_lens), sum(cycle_lens), total_updates, updates_per_epoch, period))
        print('  highest lr ever hit: {:.6e}  (alpha={}, d={}, lr_max={}, lr_min={}, inflate_max_lr={})'.format(
            best_lr, args.dc_alpha, args.dc_d, max_lr, min_lr, args.dc_inflate_max_lr))
        print('  first reached at: cycle {}/{}, epoch {}/{} (global epoch {}, optimizer update {}/{})'.format(
            cycle, len(cycle_lens), epoch_in_cycle, cycle_lens[cycle-1],
            global_epoch0 + 1, best_t + 1, total_updates))
        if ties > 1:
            print('  note: {} updates reach this same value (repeated capped peaks)'.format(ties))
        print('  update count computed from the actual training loader'
              '{}'.format(' (pseudo-label-extended)' if args.csv_test is not None else ''))
        sys.exit(0)

    do_not_save = str2bool(args.do_not_save)
    if do_not_save is False:
        save_path = args.save_path
        if save_path == 'date_time':
            save_path = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
        experiment_path=osp.join('experiments', save_path)
        args.experiment_path = experiment_path
        os.makedirs(experiment_path, exist_ok=True)

        config_file_path = osp.join(experiment_path,'config.cfg')
        write_training_config(args, config_file_path)
    else: experiment_path=None

    csv_train = args.csv_train
    csv_val = csv_train.replace('train', 'val')

    # training for artery-vein segmentation
    if 'av' in csv_train:
        n_classes=4
        label_values=[0, 85, 170, 255]
    else:
        n_classes=1
        label_values = [0, 255]

    # Validate structural-saliency settings before constructing the model.
    try:
        validate_structural_saliency(
            args.structural_saliency, args.model_name, n_classes, args.in_c,
            args.structural_saliency_weight, args.structural_saliency_kernel,
            args.structural_saliency_sigma, args.structural_saliency_ratio)
    except ValueError as e:
        parser.error(str(e))

    # Composable segmentation criterion, built once through the generic builder,
    # outside all FreeSDG/Raffe conditionals: vanilla LwNet and every
    # augmentation variant use exactly the same criterion. Validation runs once
    # here so misconfiguration fails before anything is created.
    if n_classes == 1:
        try:
            criterion = build_segmentation_loss(args)
        except ValueError as e:
            sys.exit('Invalid loss configuration: {}'.format(e))
    else: # artery-vein segmentation keeps its original criterion untouched
        criterion = torch.nn.CrossEntropyLoss()
    # Generic boundary-loss requirement for the target-preparation path:
    # derived only from loss_boundary_weight > 0 (never from --freesdg).
    need_distance_map = bool(getattr(criterion, 'need_distance_map', False))

    print('* Instantiating loss function', str(criterion))
    if hasattr(criterion, 'formula'):
        print('* Loss formula:', criterion.formula)
    if getattr(criterion, 'cldice_mode', 'fixed') == 'adaptive':
        print('* Adaptive clDice weight (third-party-inspired; DECL exact rule not in hand): '
              'w_eff = clamp({:g} * (1 + {:g} * (1 - S_ema)), 0, {:g}), '
              'S_ema = 0.9*S_ema + 0.1*(1 - clDice_batch)'.format(
                  criterion.weights['cldice'], criterion.cldice_kappa,
                  2.0 * criterion.weights['cldice']))


    print("* Creating Dataloaders, batch size = {}, workers = {}".format(bs, args.num_workers))
    train_loader, val_loader = get_train_val_loaders(csv_path_train=csv_train, csv_path_val=csv_val, batch_size=bs, tg_size=tg_size, label_values=label_values, num_workers=args.num_workers, freesdg_cfg=freesdg_cfg, need_distance_map=need_distance_map, need_structural_saliency=args.structural_saliency)

    # Raffe executes per sample inside TrainDataset.__getitem__. Report the
    # actual routing once so a cuda:N / workers combination is visible in logs.
    if args.freesdg and args.freesdg_aug_mode in ('raffe_filter', 'raffe_smooth_mix'):
        aug_device = getattr(train_loader.dataset, 'freesdg_aug_device', None) or 'cpu'
        print('* Raffe routing: model={}; Raffe augmentation={} ({} workers)'.format(
            args.device, aug_device, args.num_workers))

    # grad_acc_steps: if I want to train with a fake_bs=K but the actual bs I want is bs=N, then you use
    # grad_acc_steps = N/K - 1.
    # Example: bs=4, fake_bs=4 -> grad_acc_steps = 0 (default)
    # Example: bs=4, fake_bs=2 -> grad_acc_steps = 1
    # Example: bs=4, fake_bs=1 -> grad_acc_steps = 3


    print('* Instantiating a {} model'.format(model_name))
    arch_opts = get_arch_options(args)
    model = get_arch(model_name, in_c=args.in_c, n_classes=n_classes, **arch_opts)
    model = model.to(device)

    print("Total params: {0:,}".format(sum(p.numel() for p in model.parameters() if p.requires_grad)))
    print('* Architecture summary:')
    print('  model_name={}'.format(model_name))
    print('  U1=LittleUNet[8,16,32]')
    print('  U2 family={}'.format(args.u2_arch))
    if args.u2_arch == 'fr_multi':
        print('  FR variant={}'.format('lite' if args.fr_lite else 'full'))
        print('  FR base channels={}'.format(args.fr_u2_base_channels))
        print('  FR dilations={}'.format(format_fr_u2_dilations(args.fr_u2_dilations)))
        if args.fr_lite:
            print('  FR channels=4/8/16')
            print('  FR fusion stages=3')
    print('  cross_stage_bridge={} scales={} init={}'.format(
        args.cross_stage_bridge, args.cross_stage_bridge_scales, args.cross_stage_bridge_init))
    print('  cross_gate_fusion={}'.format(args.cross_gate_fusion))
    print('  sarf_fusion={}'.format(args.sarf_fusion))
    print('  proto_gate={}'.format(args.proto_gate))
    print('  dwt_fusion={} stage={}'.format(
        args.dwt_fusion,
        'u2_bottleneck' if args.dwt_fusion != 'none' else 'off'))
    print('  structural_saliency={}'.format(args.structural_saliency))
    print('  spectral_gate={}'.format(args.spectral_gate))
    print('  msfpm_lite={}'.format(args.msfpm_lite))
    print('  dsea_fusion={}'.format(args.dsea_fusion))
    print('  trainable_params={}'.format(
        sum(p.numel() for p in model.parameters() if p.requires_grad)))
    # D024 budget enforcement for every admitted config family (ticket 53
    # fix 5c): the research runner validates the actual trainable count for
    # every model it trains and fails on an over-cap admitted config. The
    # legacy excluded scopes (big_wnet, FR-U2) stay constructible so old
    # configs and checkpoints keep loading; their report says so explicitly.
    try:
        budget_report = validate_param_budget(model)
    except ValueError as e:
        sys.exit(str(e))
    if budget_report is not None:
        print('  ' + format_param_budget(budget_report))
    optimizer = torch.optim.Adam(model.parameters(), lr=max_lr)

    # Structural-saliency target builder is constructed once, on the
    # training device, with no trainable parameters. Never part of the model or
    # the optimizer.
    structural_target_builder = None
    if args.structural_saliency:
        structural_target_builder = StructuralSaliencyTarget(
            kernel_size=args.structural_saliency_kernel,
            sigma=args.structural_saliency_sigma,
            ratio=args.structural_saliency_ratio,
        ).to(device)
        structural_target_builder.eval()
        print('Structural saliency self-supervision: ENABLED')
        print('  decoder branch: U-Net 1 encoder -> auxiliary U-Net decoder')
        print('  output channels: 3')
        print('  reconstruction loss: MSE')
        print('  weight: {}'.format(args.structural_saliency_weight))
        print('  Gaussian kernel: {}'.format(args.structural_saliency_kernel))
        print('  Gaussian sigma: {}'.format(args.structural_saliency_sigma))
        print('  HFC ratio: {}'.format(args.structural_saliency_ratio))
        print('  target source: geometrically synchronized non-frequency-augmented RGB image')
        print('  inference branch: disabled')
    else:
        print('Structural saliency self-supervision: disabled')

    ### TRAINING WITH PSEUDO-LABELS
    csv_test = args.csv_test
    path_test_preds = args.path_test_preds
    checkpoint_folder = args.checkpoint_folder
    if csv_test is not None:
        print('Training with pseudo-labels, completing training set with predictions on test set')
        from utils.get_loaders import build_pseudo_dataset
        tr_im_list, tr_gt_list, tr_mask_list = build_pseudo_dataset(csv_train, csv_test, path_test_preds)
        train_loader.dataset.im_list = tr_im_list
        train_loader.dataset.gt_list = tr_gt_list
        train_loader.dataset.mask_list = tr_mask_list
        print('* Loading weights from previous checkpoint={}'.format(checkpoint_folder))
        model, stats, optimizer_state_dict = load_model(model, checkpoint_folder, device=device, with_opt=True)
        optimizer.load_state_dict(optimizer_state_dict)
        for i, param_group in enumerate(optimizer.param_groups):
            param_group['lr'] = max_lr
            param_group['initial_lr'] = max_lr


    # scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=cycle_lens[0] * len(train_loader), eta_min=0)
    # Optimizer update budget, computed after the pseudo-label branch above so an
    # extended train set is accounted for. Shared with the --dc_show_max_lr query.
    updates_per_epoch, total_planned_updates, dc_period = resolve_optimizer_budget(
        len(train_loader), grad_acc_steps, cycle_lens, args.dc_period)

    if args.scheduler == 'damped_cosine':
        # The original scheduler oscillation spans TWO cycles (decay over one
        # T_max = cycle_lens[0]*len(train_loader) step cycle, rise over the next),
        # so the matching damped-cosine period is 2*cycle_lens[0]*updates_per_epoch.
        try:
            validate_damped_cosine_config(total_planned_updates, dc_period, args.dc_alpha, args.dc_d,
                                          max_lr, min_lr, inflate_max_lr=args.dc_inflate_max_lr)
        except DampedCosineError as e:
            sys.exit('invalid damped_cosine configuration: {}'.format(e))
        scheduler = DampedCosineLRSchedule(optimizer, total_updates=total_planned_updates,
                                           period=dc_period, alpha=args.dc_alpha, d=args.dc_d,
                                           lr_max=max_lr, lr_min=min_lr,
                                           inflate_max_lr=args.dc_inflate_max_lr)
    else:
        # Default scheduler: eta_min=0 regardless of --min_lr (original
        # behavior). T_max counts scheduler steps, and the LR schedule now
        # advances once per real optimizer update (ticket 53 fix 1), so one
        # oscillation spans cycle_lens[0] epochs via updates_per_epoch. For
        # grad_acc_steps=0 this equals the historical cycle_lens[0] *
        # len(train_loader) exactly.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cycle_lens[0] * updates_per_epoch, eta_min=0)
    setattr(optimizer, 'max_lr', max_lr)  # store it inside the optimizer for accessing to it later
    setattr(scheduler, 'cycle_lens', cycle_lens)
    setattr(scheduler, 'kind', args.scheduler)

    print('* Scheduler: {} -- {} planned optimizer updates ({} per epoch x {} epochs)'.format(
        args.scheduler, total_planned_updates, updates_per_epoch, sum(cycle_lens)))
    if args.scheduler == 'damped_cosine':
        print('  damped_cosine: alpha={}, d={}, period={} updates, lr_max={}, lr_min={}, inflate_max_lr={}'.format(
            args.dc_alpha, args.dc_d, dc_period, max_lr, min_lr, args.dc_inflate_max_lr))



    print('* Starting to train\n','-' * 10)


    result = train_model(model, optimizer, criterion, train_loader, val_loader, scheduler, grad_acc_steps,
                         metric, experiment_path, epoch_checkpointing_from=args.epoch_checkpointing_from,
                         metric_tolerances=args.metric_tolerances, do_not_save=do_not_save,
                         structural_target_builder=structural_target_builder,
                         structural_saliency_weight=args.structural_saliency_weight)

    print("val_auc: %s" % result['val_auc'])
    print("val_dice: %s" % result['val_dice'])
    print("val_loss: %s" % result['val_loss'])
    print("best_cycle: %d" % result['best_cycle'])
    print("best_epoch_in_cycle: %d" % result['best_epoch_in_cycle'])
    print("best_global_epoch: %d" % result['best_global_epoch'])
    if do_not_save is False:
        if result['selected_metrics'] is None:
            print('No valid checkpoint was selected; validation metrics were non-finite.')
            sys.exit(1)
        # file = open(osp.join(experiment_path, 'val_metrics.txt'), 'w')
        # file.write(str(m1)+ '\n')
        # file.write(str(m2)+ '\n')
        # file.write(str(m3)+ '\n')
        # file.close()

        with open(osp.join(experiment_path, 'val_metrics.txt'), 'w') as f:
            print('Best AUC = {:.2f}\nBest DICE = {:.2f}\nBest loss = {:.8f}\nBest cycle = {}\nBest epoch in cycle = {}\nBest global epoch = {}'.format(
                100 * result['val_auc'], 100 * result['val_dice'], result['val_loss'], result['best_cycle'],
                result['best_epoch_in_cycle'], result['best_global_epoch']), file=f)
