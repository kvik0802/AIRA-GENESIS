#!/usr/bin/env python3
"""Sample runner: TwIL-8B full-weight experiment, seed 42, max reasoning.

Target hardware: NVIDIA A100/H100 with 80 GB VRAM per GPU (1 or 2 GPUs).
TwIL-8B (webAI-Official/TwIL-8B, ~8.79B parameters) is loaded in full float32
precision for training with Adafactor and verified-reward GRPO. The estimated
full-weight training budget is about 75.5 GiB on one 80 GB GPU or 59.1 GiB per
GPU on two. T4 x2 (16 GB each) is not sufficient; the preflight fails clearly.

Usage (from a checkout with rsi_full_experiment.py and rsi_reasoning_ext.py):
    python sample_seed42_twil_h100.py --preflight
    python sample_seed42_twil_h100.py --state-root /kaggle/working/aira_twil_seed42
    python sample_seed42_twil_h100.py --profile quick --state-root ./aira_twil_quick
    python sample_seed42_twil_h100.py --print-config

Profiles:
    max   (default) verbose TwIL variant and the largest allowed loop settings:
          GRPO group 8, tasks 8, epochs 3, max tokens 256; 10 weight
          generations; 5 meta trials; 5 proposal attempts.
    quick           smaller settings for a smoke run (still full-weight).

Environment overrides are respected: an existing environment variable is not
overwritten by the profile defaults. Outputs are written under
<state-root>/finetune/full_weights_rsi/seed_42/ with aggregate metrics in
<state-root>/finetune/full_weights_rsi/aggregate_metrics.json.

Honesty: this experiment produces measurements. It does not prove recursive
self-improvement; every report keeps rsi_established = False.
"""
import argparse
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MODEL_ID = 'webAI-Official/TwIL-8B'
SEED = 42

MAX_PROFILE = {
    'AIRA_TWIL_VARIANT': 'verbose',
    'AIRA_FULL_OPTIMIZER': 'adafactor',
    'AIRA_ENABLE_GRPO': '1',
    'AIRA_GRPO_GROUP_SIZE': '8',
    'AIRA_GRPO_TASKS': '8',
    'AIRA_GRPO_EPOCHS': '3',
    'AIRA_GRPO_MAX_TOKENS': '256',
    'AIRA_RSI_WEIGHT_GENERATIONS': '10',
    'AIRA_META_TRIALS': '5',
    'AIRA_PROPOSAL_ATTEMPTS': '5',
    'AIRA_REPLAY_CAP': '128',
    'AIRA_WARMUP_EXAMPLES': '256',
    'AIRA_EXPAND_WEB': '1',
    'AIRA_RSI_RESUME': '1',
}
QUICK_PROFILE = {
    'AIRA_TWIL_VARIANT': 'verbose',
    'AIRA_FULL_OPTIMIZER': 'adafactor',
    'AIRA_ENABLE_GRPO': '1',
    'AIRA_GRPO_GROUP_SIZE': '4',
    'AIRA_GRPO_TASKS': '2',
    'AIRA_GRPO_EPOCHS': '2',
    'AIRA_GRPO_MAX_TOKENS': '128',
    'AIRA_RSI_WEIGHT_GENERATIONS': '2',
    'AIRA_META_TRIALS': '2',
    'AIRA_PROPOSAL_ATTEMPTS': '3',
    'AIRA_REPLAY_CAP': '128',
    'AIRA_WARMUP_EXAMPLES': '64',
    'AIRA_EXPAND_WEB': '0',
    'AIRA_RSI_RESUME': '1',
}


def configure_environment(profile):
    """Apply the profile defaults, seed 42, and keep explicit env overrides."""
    values = dict(MAX_PROFILE if profile == 'max' else QUICK_PROFILE)
    os.environ.setdefault('AIRA_RSI_SEEDS', str(SEED))
    for key, value in values.items():
        os.environ.setdefault(key, value)
    # Single seed 42 is this sample's fixed identity unless the caller sets a
    # different AIRA_RSI_SEEDS before launching.
    if not os.environ.get('AIRA_RSI_SEEDS', '').strip():
        os.environ['AIRA_RSI_SEEDS'] = str(SEED)
    return {key: os.environ.get(key) for key in
            ['AIRA_RSI_SEEDS', 'AIRA_TWIL_VARIANT', 'AIRA_FULL_OPTIMIZER',
             'AIRA_ENABLE_GRPO', 'AIRA_GRPO_GROUP_SIZE', 'AIRA_GRPO_TASKS',
             'AIRA_GRPO_EPOCHS', 'AIRA_GRPO_MAX_TOKENS',
             'AIRA_RSI_WEIGHT_GENERATIONS', 'AIRA_META_TRIALS',
             'AIRA_PROPOSAL_ATTEMPTS', 'AIRA_REPLAY_CAP',
             'AIRA_WARMUP_EXAMPLES', 'AIRA_EXPAND_WEB',
             'AIRA_RSI_RESUME', 'AIRA_TRAIN_GPUS']}


def resolve_gpus(requested=None):
    """Return the GPU count to use; raises a clear error without CUDA."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA is unavailable. This sample needs an A100/H100 80 GB GPU '
            '(or two). It cannot run on CPU or a small laptop GPU.')
    available = torch.cuda.device_count()
    if requested is not None:
        if requested < 1 or requested > available:
            raise RuntimeError(
                'Requested %d GPU(s) but only %d CUDA device(s) are available.'
                % (requested, available))
        count = requested
    else:
        raw = os.environ.get('AIRA_TRAIN_GPUS', '').strip()
        if raw:
            try:
                count = int(raw)
            except ValueError:
                raise RuntimeError('AIRA_TRAIN_GPUS must be an integer.')
            if count < 1 or count > available:
                raise RuntimeError(
                    'AIRA_TRAIN_GPUS=%d but only %d CUDA device(s) are '
                    'available.' % (count, available))
        else:
            count = min(2, available)
    os.environ['AIRA_TRAIN_GPUS'] = str(count)
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    memory = [round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)
              for i in range(count)]
    print('CUDA GPUs selected:', count, '| names:', names,
          '| total VRAM GiB:', memory, flush=True)
    return count


def build_parser():
    parser = argparse.ArgumentParser(
        description='TwIL-8B full-weight RSI experiment, seed 42, '
                    'A100/H100 80 GB sample runner.')
    parser.add_argument('--profile', choices=('max', 'quick'), default='max',
                        help='max (default) uses the largest allowed settings')
    parser.add_argument('--state-root', default=None,
                        help='state directory for checkpoints and metrics')
    parser.add_argument('--gpus', type=int, default=None,
                        help='number of CUDA GPUs to use (default: min(2, available))')
    parser.add_argument('--preflight', action='store_true',
                        help='check metadata, chat template and GPU capacity only')
    parser.add_argument('--print-config', action='store_true',
                        help='print the environment profile without loading a model')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    config = configure_environment(args.profile)
    state_root = os.path.abspath(
        args.state_root or os.environ.get('AIRA_STATE_ROOT') or
        os.path.join(os.getcwd(), 'aira_state_twil_seed42'))
    config['state_root'] = state_root
    if args.print_config:
        print('Sample: model=%s seed=%s profile=%s' % (MODEL_ID, SEED, args.profile))
        print(json.dumps(config, indent=2, sort_keys=True))
        print('Note: rsi_established stays False; this is an experiment, not proof of RSI.')
        return 0
    if not args.print_config:
        print('Sample: model=%s seed=%s profile=%s' % (MODEL_ID, SEED, args.profile))
        print(json.dumps(config, indent=2, sort_keys=True), flush=True)
    try:
        import rsi_full_experiment
        world = resolve_gpus(args.gpus)
        if args.preflight:
            rsi_full_experiment.preflight(world)
            print('Preflight passed. No weights were loaded for training and no '
                  'training was started.')
            print('rsi_established is not claimed by preflight (always False).')
            return 0
        os.makedirs(state_root, exist_ok=True)
        report = rsi_full_experiment.launch(state_root)
        run_root = os.path.join(state_root, 'finetune', 'full_weights_rsi')
        summary = {
            'model': MODEL_ID,
            'seed': SEED,
            'profile': args.profile,
            'seeds': report.get('seeds'),
            'rsi_established': bool(report.get('rsi_established', False)),
            'aggregate_metrics': os.path.join(run_root, 'aggregate_metrics.json'),
            'rsi_progress': os.path.join(run_root, 'rsi_progress.png'),
            'seed_dir': os.path.join(run_root, 'seed_%d' % SEED),
            'note': ('Full-weight measurements only; not evidence of '
                     'recursive self-improvement. rsi_established stays False.'),
        }
        with open(os.path.join(run_root, 'sample_summary.json'), 'w',
                  encoding='utf-8', newline='\n') as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        print('SAMPLE RUN COMPLETE')
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print('SAMPLE RUN FAILED: %s: %s' % (type(exc).__name__, exc))
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
