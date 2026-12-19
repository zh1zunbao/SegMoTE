"""Fit Causal Head Gating on a frozen SegMoTE checkpoint."""

import argparse
import json
import math
from pathlib import Path


def read_manifests(args):
    manifests = []
    for name in args.dataset_list:
        directory = Path(args.data_dir) / name
        path = directory / 'dataset.json'
        with path.open(encoding='utf-8') as handle:
            manifest = json.load(handle)
        for split in ('training', 'validation'):
            entries = manifest.get(split)
            if not isinstance(entries, list) or not entries:
                raise ValueError(f'{path} requires a nonempty {split} list')
        manifests.append((directory, manifest))
    return manifests


def build_loader(args, manifests, split):
    from monai import transforms
    from torch.utils.data import ConcatDataset, DataLoader

    from data_loader import UniversalDataset, test_collate_fn
    from dataloaders.data_utils import Normalization, PermuteTransform, Resize

    transform = transforms.Compose([
        Resize(keys=['image', 'label'], target_size=(args.image_size, args.image_size)),
        PermuteTransform(keys=['image'], dims=(2, 0, 1)),
        transforms.ToTensord(keys=['image', 'label']),
        Normalization(keys=['image']),
    ])
    datasets = [
        UniversalDataset(args, manifest[split], list(manifest['labels'].values()),
                         transform, directory, mask_num=None, test_mode=True, max_retry=1)
        for directory, manifest in manifests
    ]
    return DataLoader(ConcatDataset(datasets), batch_size=1, shuffle=split == 'training',
                      num_workers=args.num_workers, collate_fn=test_collate_fn)


def build_model(args):
    import torch

    from checkpoint_utils import upgrade_legacy_state_dict
    from model import SegMoTE
    from segment_anything import sam_model_registry

    sam = sam_model_registry[args.model_type](args).to(args.device)
    model = SegMoTE(sam, test_mode=True, text_tokenizer_name=args.text_tokenizer_name).to(args.device)
    checkpoint = torch.load(args.pretrain_path, map_location='cpu')
    model.load_state_dict(upgrade_legacy_state_dict(checkpoint.get('model_state_dict', checkpoint)))
    # 先冻结旧权重，再创建门控参数，让门控成为唯一可训练的参数。
    model.eval().requires_grad_(False)
    model.mask_decoder.transformer.enable_head_gates()
    return model


def run_epoch(model, loader, loss_fn, gates, regularization=0.0, optimizer=None):
    import torch

    training = optimizer is not None
    num_images = len(loader.dataset)
    total = torch.zeros((), device=model.device)
    with torch.set_grad_enabled(training):
        for sample in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            labels = (sample['label'].to(model.device) > 0).float()
            bboxes = sample['gt_prompt']['bboxes'].to(model.device)
            # 图像编码无需记录梯度，训练时解码器仍会把损失梯度传回门控。
            with torch.no_grad():
                image_embedding, interm_embeddings = model.image_forward(sample['image'].to(model.device))
            for index in range(len(labels)):
                item = slice(index, index + 1)
                outputs, _, _ = model.forward_decoder(
                    image_embedding, {'bboxes': bboxes[item]},
                    interm_embeddings=interm_embeddings, test_mode=True,
                )
                loss = loss_fn(outputs['masks'], labels[item], outputs['iou_pred']) / len(labels)
                total += loss.detach()
                if training:
                    loss.backward()
            if training:
                if regularization:
                    # G+ 对门控均值用负系数，鼓励门控变大。G- 用正系数，鼓励门控变小。
                    (-regularization * torch.cat(gates).mean()).backward()
                optimizer.step()
                with torch.no_grad():
                    for gate in gates:
                        gate.clamp_(0, 1)
    return (total / num_images).item()


def gate_state(gates):
    return {name: gate.detach().cpu().clone() for name, gate in gates.items()}


def fit_gates(model, train_loader, val_loader, args):
    import torch

    from utils import FocalDice_MSELoss

    named_gates = {name: param for name, param in model.named_parameters() if param.requires_grad}
    gates = tuple(named_gates.values())
    loss_fn = FocalDice_MSELoss()
    optimizer = torch.optim.Adam(gates, lr=args.lr)
    # 预热阶段只用分割损失训练门控，得到共同起点 G0。
    for epoch in range(args.warmup_epochs):
        loss = run_epoch(model, train_loader, loss_fn, gates, optimizer=optimizer)
        print(f'G0 {epoch + 1}/{args.warmup_epochs} training loss {loss:.6f}', flush=True)

    matrices = {'G0': gate_state(named_gates)}
    validation = {}
    for name, regularization in (('G+', args.regularization), ('G-', -args.regularization)):
        # 两个分支都恢复 G0，并用相同种子和全新的 Adam 开始训练。
        model.load_state_dict(matrices['G0'], strict=False)
        torch.manual_seed(args.seed)
        optimizer = torch.optim.Adam(gates, lr=args.lr)
        best_loss = math.inf
        for epoch in range(args.num_epochs):
            loss = run_epoch(model, train_loader, loss_fn, gates, regularization, optimizer)
            val_loss = run_epoch(model, val_loader, loss_fn, gates)
            print(f'{name} {epoch + 1}/{args.num_epochs} training loss {loss:.6f} '
                  f'validation loss {val_loss:.6f}', flush=True)
            # 每个分支保留验证集分割损失最低的一轮门控。
            if val_loss < best_loss:
                best_loss = val_loss
                matrices[name] = gate_state(named_gates)
        validation[name] = best_loss
    return {'gates': matrices, 'validation_loss': validation, 'config': vars(args)}


def main():
    parser = argparse.ArgumentParser(
        description='Fit 16 attention head gates with bounding-box prompts on frozen SegMoTE.',
    )
    parser.add_argument('--data_dir', default='dataset')
    parser.add_argument('--dataset_list', nargs='+', required=True,
                        help='Dataset directories with training and validation in dataset.json')
    parser.add_argument('--pretrain_path', required=True, help='Complete SegMoTE checkpoint')
    parser.add_argument('--sam_checkpoint', default=None)
    parser.add_argument('--model_type', default='vit_b')
    parser.add_argument('--text_tokenizer_name', default='openai/clip-vit-base-patch32')
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--warmup_epochs', type=int, default=1)
    parser.add_argument('--num_epochs', type=int, default=5, help='Epochs per regularized branch')
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--regularization', type=float, default=0.1,
                        help='Magnitude of the signed linear penalty on mean gate value')
    parser.add_argument('--output', default='work_dir/chg_gates.pth')
    args = parser.parse_args()
    if args.warmup_epochs < 1 or args.num_epochs < 1:
        parser.error('warmup_epochs and num_epochs must be positive')
    if not all(math.isfinite(value) and value > 0 for value in (args.lr, args.regularization)):
        parser.error('lr and regularization must be finite and positive')
    try:
        manifests = read_manifests(args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    import torch

    torch.manual_seed(args.seed)
    train_loader = build_loader(args, manifests, 'training')
    val_loader = build_loader(args, manifests, 'validation')
    model = build_model(args)
    checkpoint = fit_gates(model, train_loader, val_loader, args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    print(f'Saved CHG gates to {output}')


if __name__ == '__main__':
    main()
