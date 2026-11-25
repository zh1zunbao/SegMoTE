import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


def read_manifests(data_dir, dataset_list):
    manifests = []
    split_paths = {split: set() for split in ('training', 'validation', 'testing')}
    for code in dataset_list:
        dataset_dir = Path(data_dir) / code
        manifest_path = dataset_dir / 'dataset.json'
        with manifest_path.open(encoding='utf-8') as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict) or not isinstance(manifest.get('labels'), dict) or not manifest['labels']:
            raise ValueError(f'{manifest_path} needs a nonempty labels mapping')

        for split in ('training', 'validation', 'test', 'testing'):
            required = split in ('training', 'validation')
            entries = manifest.get(split, [])
            if not isinstance(entries, list) or (required and not entries):
                raise ValueError(f'{manifest_path} needs a nonempty {split} list' if required
                                 else f'{manifest_path} needs a list for {split}')
            paths = split_paths[split if required else 'testing']
            for entry in entries:
                if not required and isinstance(entry, str):
                    entry = {'image': entry}
                if not isinstance(entry, dict) or 'image' not in entry or (required and 'label' not in entry):
                    raise ValueError(f'{manifest_path} has an invalid {split} entry: {entry!r}')
                for key in ('image', 'label'):
                    if key not in entry:
                        continue
                    if not isinstance(entry[key], str) or not entry[key]:
                        raise ValueError(f'{manifest_path} has an invalid {key} in {split}')
                    paths.add((dataset_dir / entry[key]).resolve())
        manifests.append((code, dataset_dir, manifest))

    for first, second in (('training', 'validation'), ('training', 'testing'), ('validation', 'testing')):
        overlap = split_paths[first] & split_paths[second]
        if overlap:
            raise ValueError(f'{first} and {second} overlap at {min(overlap)}')
    for split in ('training', 'validation'):
        for path in split_paths[split]:
            if not path.is_file():
                raise FileNotFoundError(f'Missing {split} image or label: {path}')
    return manifests


def collate_gt_batch(samples):
    from data_loader import test_collate_fn

    return [test_collate_fn([sample]) for sample in samples]


def build_loader(args, manifests, split, device):
    from monai import transforms
    from torch.utils.data import ConcatDataset, DataLoader

    from data_loader import UniversalDataset
    from dataloaders.data_utils import Normalization, PermuteTransform, Resize

    transform = transforms.Compose([
        Resize(keys=['image', 'label'], target_size=(args.image_size, args.image_size)),
        PermuteTransform(keys=['image'], dims=(2, 0, 1)),
        transforms.ToTensord(keys=['image', 'label']),
        Normalization(keys=['image']),
    ])
    datasets = [
        UniversalDataset(args, manifest[split], list(manifest['labels'].values()), transform,
                         dataset_dir, mask_num=None, test_mode=True, max_retry=1)
        for _, dataset_dir, manifest in manifests
    ]
    return DataLoader(
        ConcatDataset(datasets), batch_size=args.batch_size, shuffle=split == 'training',
        num_workers=args.num_workers, pin_memory=device.type == 'cuda', collate_fn=collate_gt_batch,
    )


def run_epoch(model, loader, device, prompt_mode, kl_weight, optimizer=None):
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm

    from evidential import evidential_loss

    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, device=device)
    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, desc='Training' if training else 'Validation'):
            if training:
                optimizer.zero_grad(set_to_none=True)
            for sample in batch:
                labels = sample['label'].to(device) > 0
                prompt_keys = ('point_coords', 'point_labels') if prompt_mode == 'points' else ('bboxes',)
                with torch.no_grad():
                    image_embedding, interm_embeddings = model.image_forward(sample['image'].to(device))
                    if prompt_mode == 'text':
                        prompts = model.process_text_prompt(sample['target_list'])
                    else:
                        prompts = {key: sample['gt_prompt'][key].to(device) for key in prompt_keys}
                for index in range(len(labels)):
                    item = slice(index, index + 1)
                    outputs, _, _ = model.forward_decoder(
                        image_embedding, {key: value[item] for key, value in prompts.items()},
                        interm_embeddings=interm_embeddings, test_mode=True,
                    )
                    loss = evidential_loss(outputs['alpha'], labels[item], kl_weight=kl_weight)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite fusion loss for {sample["image_root"][0]}')
                    totals[0] += loss.detach() / len(labels)
                    if training:
                        (loss / (len(batch) * len(labels))).backward()
                    else:
                        target = sample['ori_label'][item].to(device) > 0
                        prediction = F.interpolate(outputs['masks'], size=target.shape[-2:], mode='bilinear',
                                                   align_corners=False) > 0
                        denominator = prediction.sum() + target.sum()
                        dice = 2 * (prediction & target).sum() / denominator.clamp_min(1)
                        totals[1] += dice / len(labels)
            if training:
                optimizer.step()
    return (totals / len(loader.dataset)).tolist()


def save_checkpoint(path, checkpoint):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temporary_path = Path(temp_dir) / path.name
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description='Train the SegMoTE Dirichlet fusion head on GT masks.')
    parser.add_argument('--data_dir', type=Path, default=Path('dataset'))
    parser.add_argument('--dataset_list', nargs='+', default=['BTCV'])
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--model_type', choices=('vit_b', 'vit_l', 'vit_h'), default='vit_b')
    parser.add_argument('--sam_checkpoint', type=Path)
    initialization = parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument('--pretrain_path', type=Path, help='Pretrained SegMoTE checkpoint.')
    initialization.add_argument('--resume', type=Path, help='Best fusion checkpoint from a previous run.')
    parser.add_argument('--prompt_mode', choices=('bboxes', 'points', 'text'), default='bboxes')
    parser.add_argument('--text_tokenizer_name', default='openai/clip-vit-base-patch32')
    parser.add_argument('--output', type=Path, help='Best checkpoint path. Defaults to the resume path when resuming.')
    parser.add_argument('--device', help='Training device. Defaults to CUDA when available, otherwise CPU.')
    parser.add_argument('--epochs', type=int, default=20, help='Total epoch count including resumed epochs.')
    parser.add_argument('--batch-size', type=int, default=1, help='Number of images per optimizer step.')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--kl-weight', type=float, default=0.01)
    parser.add_argument('--kl-warmup-epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.image_size < 16 or args.image_size % 16:
        parser.error('--image_size must be a positive multiple of 16')
    if min(args.epochs, args.batch_size) < 1 or min(args.num_workers, args.kl_warmup_epochs) < 0:
        parser.error('--epochs and --batch-size must be positive; worker and KL warmup counts must be nonnegative')
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.kl_weight) or args.kl_weight < 0:
        parser.error('--lr must be positive and --kl-weight must be nonnegative')
    if args.pretrain_path is not None and args.sam_checkpoint is None:
        parser.error('--sam_checkpoint is required with --pretrain_path')

    source = args.resume or args.pretrain_path
    output = args.output or args.resume or Path('work_dir/segmote_fusion/segmote_fusion_best.pth')
    for path in (source, args.sam_checkpoint):
        if path is not None and not path.is_file():
            parser.error(f'Checkpoint not found: {path}')
    if any(path is not None and path.resolve() == output.resolve() for path in (args.pretrain_path, args.sam_checkpoint)):
        parser.error('--output must differ from the initialization checkpoints')
    try:
        manifests = read_manifests(args.data_dir, args.dataset_list)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import numpy as np
    import torch

    from checkpoint_utils import load_model_state
    from model import SegMoTE
    from segment_anything import sam_model_registry

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        parser.error(f'Training device unavailable: {device}')
    torch.manual_seed(args.seed)
    config = {key: getattr(args, key) for key in ('image_size', 'model_type', 'prompt_mode', 'dataset_list',
                                                'text_tokenizer_name', 'seed', 'kl_weight', 'kl_warmup_epochs')}
    # Legacy SegMoTE training checkpoints may contain an argparse.Namespace.
    checkpoint = torch.load(source, map_location='cpu', weights_only=args.resume is not None)
    state = checkpoint.get('model_state_dict', checkpoint)
    start_epoch, best_val_dice = 0, -math.inf
    if args.resume is not None:
        if checkpoint.get('config') != config:
            parser.error(f'Resume configuration mismatch. Expected {checkpoint.get("config")}, got {config}')
        start_epoch, best_val_dice = checkpoint['epoch'], checkpoint['best_val_dice']
    elif any(key.removeprefix('module.').startswith('fusion_head.') for key in state):
        parser.error('Use --resume to continue training from a fusion checkpoint')

    uses_text = args.prompt_mode == 'text'
    sam = sam_model_registry[args.model_type](args).to(device)
    model = SegMoTE(
        sam, test_mode=True, dirichlet_fusion=True, load_text_tokenizer=uses_text,
        text_tokenizer_name=args.text_tokenizer_name,
        category_weights=Path(__file__).parent / 'dataloaders/categories_weight.pkl' if uses_text else None,
    ).to(device)
    allow_missing = ('fusion_head.',) if args.resume is None else ()
    load_model_state(model, state, allow_missing_prefixes=allow_missing)
    optimizer = torch.optim.AdamW(model.fusion_head.parameters(), lr=args.lr)
    if args.resume is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if output.resolve() != args.resume.resolve():
            save_checkpoint(output, checkpoint)
    del checkpoint, state

    training_loader = build_loader(args, manifests, 'training', device)
    validation_loader = build_loader(args, manifests, 'validation', device)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        np.random.seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        kl_weight = args.kl_weight * min(1.0, epoch / max(1, args.kl_warmup_epochs))
        train_loss, _ = run_epoch(model, training_loader, device, args.prompt_mode, kl_weight, optimizer)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        val_loss, val_dice = run_epoch(model, validation_loader, device, args.prompt_mode, args.kl_weight)
        print(f'Epoch {epoch}/{args.epochs} | train loss {train_loss:.5f} | '
              f'validation loss {val_loss:.5f} | validation Dice {val_dice:.5f}', flush=True)
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            save_checkpoint(output, {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
                'epoch': epoch,
                'best_val_dice': best_val_dice,
            })
    print(f'Best validation Dice {best_val_dice:.5f} | {output}')


if __name__ == '__main__':
    main()
