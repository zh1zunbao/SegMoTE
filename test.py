
import numpy as np
import random
import os
import json
from pathlib import Path
join = os.path.join
from tqdm import tqdm
from torch.backends import cudnn
import torch
import torch.distributed as dist
import torch.nn.functional as F
from segment_anything import sam_model_registry
import argparse
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import datetime
import logging
from checkpoint_utils import load_model_state, upgrade_legacy_state_dict
from evidential import evidential_loss
from model import SegMoTE, TOKEN_FUSION_MODES
from utils import FocalDice_MSELoss
from torch.nn import CrossEntropyLoss
import warnings
import re
from data_loader import get_multi_loader
from PIL import Image
import cv2


warnings.filterwarnings("ignore", category=UserWarning)

parser = argparse.ArgumentParser()
parser.add_argument('--work_dir', type=str, default='work_dir')
parser.add_argument('--task_name', type=str, default='segmote_eval')

parser.add_argument("--data_dir", type=str, default='dataset')
parser.add_argument("--dataset_list", type=str, nargs='+', default=['BTCV'])
parser.add_argument('--image_size', type=int, default=512)
parser.add_argument('--test_mode', action='store_true', default=True)
parser.add_argument('--batch_size', type=int, default=1)

parser.add_argument('--model_type', type=str, default='vit_b')
parser.add_argument('--sam_checkpoint', type=str, default=None)
parser.add_argument('--pretrain_path', type=str, default='checkpoints/segmote_best.pth')
parser.add_argument('--text_tokenizer_name', type=str, default='openai/clip-vit-base-patch32')
parser.add_argument('--output_dir', type=str, default='outputs/eval')
parser.add_argument('--no_overlays', action='store_true', help='Skip writing predicted and reference overlays.')
fusion_group = parser.add_mutually_exclusive_group()
fusion_group.add_argument('--dirichlet_fusion', action='store_true', help='Evaluate a trained Dirichlet fusion checkpoint.')
fusion_group.add_argument('--token_fusion', choices=TOKEN_FUSION_MODES, help='Evaluate one token fusion mode (default: router).')
fusion_group.add_argument(
    '--compare_token_fusion', action='store_true',
    help='Evaluate router, mean, and Dirichlet from one decoder pass per prompt.',
)
parser.add_argument('--token_fusion_json', help='Write per-image and mean IoU and Dice for single-device token fusion evaluation.')
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--mask_num', type=int, default=None)
parser.add_argument('--prompt_mode', type=str, default='bboxes')
parser.add_argument('--inter_num', type=int, default=1)

parser.add_argument('--gpu_ids', type=int, nargs='+', default=[0,1,2,3,4,5,6,7])
parser.add_argument('--multi_gpu', action='store_true')
parser.add_argument('--port', type=int, default=12361)
parser.add_argument('--dist', action='store_true', help='distributed evaluation or not')
parser.add_argument('-num_workers', type=int, default=1)

args = parser.parse_args()
if args.dirichlet_fusion and not os.path.isfile(args.pretrain_path):
    parser.error(f'Dirichlet fusion checkpoint not found at {args.pretrain_path}')
if args.compare_token_fusion and (args.multi_gpu or args.dist or args.inter_num != 1 or args.batch_size != 1):
    parser.error('--compare_token_fusion requires one device, --inter_num 1, and --batch_size 1')
if args.token_fusion_json and (args.multi_gpu or args.dist or args.dirichlet_fusion):
    parser.error('--token_fusion_json requires single-device token fusion evaluation')
os.environ["CUDA_VISIBLE_DEVICES"] = ','.join([str(i) for i in args.gpu_ids])

logger = logging.getLogger(__name__)
LOG_OUT_DIR = join(args.work_dir, args.task_name)
EVAL_SEED = 42

MODEL_SAVE_PATH = join(args.work_dir, args.task_name)
if args.multi_gpu:
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)


COLOR_PALETTE = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
    (128, 0, 255),
    (255, 128, 0),
    (128, 255, 0),
    (0, 128, 255),
    (255, 0, 128),
    (0, 255, 128),
    (128, 128, 0),
    (128, 0, 128),
    (0, 128, 128),
    (64, 64, 255),
    (64, 255, 64),
    (255, 64, 64),
    (192, 192, 192),
    (0, 0, 0),
]


def build_model(args):
    uses_text = args.prompt_mode == 'text'
    category_weights = 'dataloaders/categories_weight.pkl' if uses_text else None
    sam = sam_model_registry[args.model_type](args).to(args.device)
    segmote = SegMoTE(
        sam,
        test_mode=args.test_mode,
        category_weights=category_weights,
        text_tokenizer_name=args.text_tokenizer_name,
        dirichlet_fusion=args.dirichlet_fusion,
        load_text_tokenizer=uses_text,
        token_fusion=args.token_fusion or 'router',
    ).to(args.device)
    if args.multi_gpu:
        segmote = DDP(segmote, device_ids=[args.rank], output_device=args.rank)
    return segmote

RESULT_SAVE_DIR = args.output_dir

class BaseTester:
    def __init__(self, model, dataloaders, args):
        self.model = model
        self.dataloaders = dataloaders
        self.args = args
        self.set_loss_fn()
        if args.pretrain_path is not None or args.dirichlet_fusion:
            self.load_checkpoint(args.pretrain_path)
        else:
            self.start_epoch = 0

    def set_loss_fn(self):
        self.seg_loss = FocalDice_MSELoss()
        self.ce_loss = CrossEntropyLoss()


    def load_checkpoint(self, ckp_path):
        if not ckp_path or not os.path.isfile(ckp_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckp_path}")
        if self.args.multi_gpu:
            dist.barrier()
        # Legacy SegMoTE training checkpoints may contain an argparse.Namespace.
        checkpoint = torch.load(ckp_path, map_location='cpu', weights_only=False)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        target_model = self.model.module if self.args.multi_gpu else self.model
        has_fusion_weights = any(key.removeprefix('module.').startswith('fusion_head.') for key in state_dict)
        if self.args.dirichlet_fusion:
            if not has_fusion_weights:
                raise ValueError(f'Dirichlet fusion weights missing from {ckp_path}')
            config = checkpoint.get('config', {})
            settings = ['model_type', 'image_size', 'prompt_mode']
            if self.args.prompt_mode == 'text':
                settings.append('text_tokenizer_name')
            for key in settings:
                if key in config and getattr(self.args, key) != config[key]:
                    raise ValueError(f'Fusion checkpoint requires --{key} {config[key]!r}, '
                                     f'got {getattr(self.args, key)!r}')
            load_model_state(target_model, state_dict)
        else:
            if has_fusion_weights:
                raise ValueError('Pass --dirichlet_fusion to evaluate the fusion checkpoint')
            if self.args.compare_token_fusion or self.args.token_fusion is not None:
                load_model_state(target_model, state_dict)
            else:
                target_model.load_state_dict(upgrade_legacy_state_dict(state_dict), strict=False)
        print(f"Loaded checkpoint from {ckp_path}")

    def mask_loss(self, outputs, labels, routing_loss=0.0):
        if self.args.dirichlet_fusion:
            return evidential_loss(outputs['alpha'], labels > 0)
        return self.seg_loss(outputs['masks'], labels.float(), outputs['iou_pred']) + 0.01 * routing_loss


    def get_iou_and_dice(self, pred, label):
        assert pred.shape == label.shape
        pred = (torch.sigmoid(pred) > 0.5)
        label = (label > 0)
        intersection = torch.logical_and(pred, label).sum(dim=(1, 2, 3))
        union = torch.logical_or(pred, label).sum(dim=(1, 2, 3))
        iou = intersection.float() / (union.float() + 1e-8)
        dice = (2 * intersection.float()) / (pred.sum(dim=(1, 2, 3)) + label.sum(dim=(1, 2, 3)) + 1e-8)
        return iou.mean().item(), dice.mean().item()

    def postprocessing_mask(self, pred_masks, ori_size):
        masks = F.interpolate(pred_masks, ori_size, mode='bilinear')
        return masks

    @staticmethod
    def average_metrics(scores):
        return {
            'iou': float(np.mean([score['iou'] for score in scores])),
            'dice': float(np.mean([score['dice'] for score in scores])),
        }

    def interaction(self, model, image_embedding, low_masks, mask_preds, labels,interm_embeddings,if_prompt,test_mode):
        with torch.no_grad():
            for inter in range(self.args.inter_num-1):
                prompts = model.supervised_prompts(None, labels, mask_preds, low_masks, 'points')
                outputs, _, _ = model.forward_decoder(
                    image_embedding,
                    prompts,
                    interm_embeddings=interm_embeddings,
                    if_prompt=if_prompt,
                    test_mode=test_mode,
                )
                mask_preds, low_masks = outputs['masks'], outputs['low_res_masks']
            loss = self.mask_loss(outputs, labels)
        return loss, mask_preds

    def save_overlay_mask(
        self,
        image_path: str,
        pred_logits: torch.Tensor,
        cls_name: str,
        cls_idx: int,
        save_dir: str = RESULT_SAVE_DIR,
        alpha: float = 0.3
    ):
        try:
            img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img is None:
                pil_img = Image.open(image_path).convert("RGB")
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            return

        H, W = img.shape[:2]

        with torch.no_grad():
            mask = (torch.sigmoid(pred_logits) > 0.5).float()
        mask = mask.squeeze().detach().cpu().numpy().astype(np.uint8)

        if mask.shape != (H, W):
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

        overlay = img.copy()

        color = COLOR_PALETTE[cls_idx % len(COLOR_PALETTE)]
        color_layer = np.zeros_like(img, dtype=np.uint8)
        color_layer[:, :] = np.array(color, dtype=np.uint8)

        blended_full = cv2.addWeighted(img, 1 - alpha, color_layer, alpha, 0)
        m = mask.astype(bool)
        overlay[m] = blended_full[m]

        base = os.path.splitext(os.path.basename(image_path))[0]
        safe_cls = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(cls_name))
        out_path = os.path.join(save_dir, f"{base}__{safe_cls}.png")

        os.makedirs(save_dir, exist_ok=True)
        cv2.imwrite(out_path, overlay)

    def save_overlay_multi(
            self,
            image_path: str,
            overlays,
            save_dir: str = RESULT_SAVE_DIR,
            alpha: float = 0.45,
            dice: float = 0.0,
    ):


        try:
            img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img is None:
                pil_img = Image.open(image_path).convert("RGB")
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            return

        H, W = img.shape[:2]
        overlay_img = img.copy()

        for pred_logits, cls_idx, cls_name in overlays:
            with torch.no_grad():
                mask = (torch.sigmoid(pred_logits) > 0.5).float()
            mask = mask.squeeze().detach().cpu().numpy().astype(np.uint8)
            if mask.shape != (H, W):
                mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

            color = COLOR_PALETTE[cls_idx % len(COLOR_PALETTE)]
            color_layer = np.zeros_like(overlay_img, dtype=np.uint8)
            color_layer[:, :] = np.array(color, dtype=np.uint8)


            blended_full = cv2.addWeighted(overlay_img, 1 - alpha, color_layer, alpha, 0)
            m = mask.astype(bool)
            overlay_img[m] = blended_full[m]

        base = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.join(save_dir, f"{base}__multi__{dice}.png")
        os.makedirs(save_dir, exist_ok=True)
        cv2.imwrite(out_path, overlay_img)

    @torch.no_grad()
    def test(self):
        device = self.args.device
        self.model.eval()
        if self.args.multi_gpu:
            model = self.model.module
            dist.barrier()
        else:
            model = self.model

        compare = self.args.compare_token_fusion
        selected_mode = self.args.token_fusion or 'router'
        modes = TOKEN_FUSION_MODES if compare else (selected_mode,)
        decoder_options = {'return_token_fusion_modes': True} if compare else {}

        per_image = []
        for batch_input in tqdm(self.dataloaders):
            images, labels = batch_input["image"].to(device), batch_input["label"].to(device).type(torch.long)
            ori_labels = batch_input["ori_label"].to(device).type(torch.long)
            target_list = batch_input['target_list']
            if_prompt = batch_input['is_group_a']

            gt_prompt = batch_input["gt_prompt"]
            image_root = batch_input["image_root"][0]

            text_prompt = model.process_text_prompt(target_list) if self.args.prompt_mode == 'text' else None
            image_embedding,interm_embeddings = model.image_forward(images)

            test_prompts = {}
            category_scores = {mode: [] for mode in modes}
            category_losses = []
            overlays_to_save = {mode: [] for mode in modes}
            overlays_to_save_label = []
            for cls_idx in range(len(target_list)):
                labels_cls = labels[cls_idx:cls_idx+1]
                ori_labels_cls = ori_labels[cls_idx:cls_idx+1]
                if self.args.prompt_mode == 'bboxes':
                    test_prompts['bboxes'] = gt_prompt['bboxes'][cls_idx:cls_idx+1].to(device)
                elif self.args.prompt_mode == 'points':
                    test_prompts['point_coords'] = gt_prompt['point_coords'][cls_idx:cls_idx+1].to(device)
                    test_prompts['point_labels'] = gt_prompt['point_labels'][cls_idx:cls_idx+1].to(device)
                elif self.args.prompt_mode == 'text':
                    test_prompts['text_inputs'] = text_prompt['text_inputs'][cls_idx:cls_idx+1].to(device)
                else:
                    print('Please setting correct prompt mode')


                outputs,loss_moe,_ = model.forward_decoder(
                    image_embedding,
                    test_prompts,
                    interm_embeddings=interm_embeddings,
                    test_mode=self.args.test_mode,
                    **decoder_options,
                )

                if compare:
                    masks_by_mode = outputs['token_fusion_masks']
                else:
                    mask_preds = outputs['masks']
                    loss = self.mask_loss(outputs, labels_cls, loss_moe)
                    if self.args.inter_num > 1:
                        image_embedding = image_embedding.detach()
                        loss, mask_preds = self.interaction(
                            model,
                            image_embedding,
                            outputs['low_res_masks'],
                            mask_preds,
                            labels_cls,
                            interm_embeddings,
                            if_prompt,
                            self.args.test_mode,
                        )
                    category_losses.append(loss.item())
                    masks_by_mode = {selected_mode: mask_preds}

                for mode in modes:
                    ori_preds = self.postprocessing_mask(masks_by_mode[mode], ori_labels_cls.shape[-2:])
                    iou, dice = self.get_iou_and_dice(ori_preds, ori_labels_cls)
                    category_scores[mode].append({'iou': iou, 'dice': dice})
                    if not self.args.no_overlays:
                        overlays_to_save[mode].append((ori_preds, cls_idx, str(target_list[cls_idx])))

                if not self.args.no_overlays:
                    overlays_to_save_label.append((labels_cls, cls_idx, str(target_list[cls_idx])))

            image_scores = {mode: self.average_metrics(scores) for mode, scores in category_scores.items()}
            per_image.append({'image': image_root, 'num_classes': len(target_list), 'metrics': image_scores})

            if not self.args.no_overlays:
                for mode in modes:
                    output_dir = join(self.args.output_dir, mode) if compare else self.args.output_dir
                    self.save_overlay_multi(
                        image_path=image_root,
                        overlays=overlays_to_save[mode],
                        save_dir=output_dir,
                        alpha=0.3,
                        dice=image_scores[mode]['dice'],
                    )
                self.save_overlay_multi(
                    image_path=image_root,
                    overlays=overlays_to_save_label,
                    save_dir=join(self.args.output_dir, 'labels'),
                    alpha=0.3,
                    dice=image_scores[selected_mode]['dice'],
                )

            if compare:
                for mode, score in image_scores.items():
                    logger.info('%s, %s, iou: %.4f, dice: %.4f', image_root, mode, score['iou'], score['dice'])
            else:
                score = image_scores[selected_mode]
                logger.info(
                    '%s, loss: %.4f, iou: %.4f, dice: %.4f',
                    image_root, np.mean(category_losses), score['iou'], score['dice'],
                )

        if not per_image:
            raise RuntimeError('No images were evaluated')
        mean_metrics = {
            mode: self.average_metrics([sample['metrics'][mode] for sample in per_image]) for mode in modes
        }
        if self.args.multi_gpu:
            score = mean_metrics[selected_mode]
            local_metrics = torch.tensor([score['iou'], score['dice']], device=device)
            dist.all_reduce(local_metrics, op=dist.ReduceOp.SUM)
            iou, dice = (local_metrics / dist.get_world_size()).tolist()
            mean_metrics[selected_mode] = {'iou': iou, 'dice': dice}

        if compare:
            print(f'Token fusion comparison over {len(per_image)} images')
            for mode, score in mean_metrics.items():
                message = f"{mode:>9}  Dice {score['dice']:.6f}  IoU {score['iou']:.6f}"
                logger.info(message)
                print(message)
        else:
            score = mean_metrics[selected_mode]
            for name, metric in (('Dice', 'dice'), ('IoU', 'iou')):
                message = f"{'*'*10} Image Avg {name}: {score[metric]:.4f} {'*'*10}"
                logger.info(message)
                print(message)

        if self.args.token_fusion_json:
            output_path = Path(self.args.token_fusion_json)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result = {
                'config': dict(vars(self.args), device=str(device), seed=EVAL_SEED),
                'num_images': len(per_image),
                'mean': mean_metrics,
                'per_image': per_image,
            }
            with output_path.open('w', encoding='utf-8') as output:
                json.dump(result, output, indent=2, ensure_ascii=False)
                output.write('\n')
            print(f'Wrote token fusion metrics to {output_path}')

        logger.info(f'args : {self.args}')
        logger.info('=====================================================================')


def init_seeds(seed=0, cuda_deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda_deterministic:
        cudnn.deterministic = True
        cudnn.benchmark = False
    else:
        cudnn.deterministic = False
        cudnn.benchmark = True

def device_config(args):
    try:
        if not args.multi_gpu:
            if args.device == 'cuda':
                args.device = torch.device('cuda:0')
            else:
                args.device = torch.device(args.device)
        else:
            args.nodes = 1
            args.ngpus_per_node = len(args.gpu_ids)
            args.world_size = args.nodes * args.ngpus_per_node
    except RuntimeError as e:
        print(e)

def main():
    print('*'*100)
    for key, value in vars(args).items():
        print(key + ': ' + str(value))
    print('*'*100)
    mp.set_sharing_strategy('file_system')
    device_config(args)
    if args.multi_gpu:
        mp.spawn(main_worker, nprocs=args.world_size, args=(args, ))
    else:
        random.seed(EVAL_SEED)
        np.random.seed(EVAL_SEED)
        torch.manual_seed(EVAL_SEED)
        dataloaders = get_multi_loader(args)
        model = build_model(args)
        tester = BaseTester(model, dataloaders, args)
        tester.test()

def main_worker(rank, args):
    setup(rank, args.world_size)
    torch.cuda.set_device(rank)
    args.device = torch.device(f"cuda:{rank}")
    args.rank = rank
    args.gpu_info = {"gpu_count":args.world_size, 'gpu_name':rank}
    init_seeds(2023 + rank)

    cur_time = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    logging.basicConfig(
        format='[%(asctime)s] - %(message)s',
        datefmt='%Y/%m/%d %H:%M:%S',
        level=logging.INFO if rank in [-1, 0] else logging.WARN,
        filemode='w',
        filename=os.path.join(LOG_OUT_DIR, f'{args.prompt_mode}_output_{cur_time}.log'))

    dataloaders = get_multi_loader(args)
    model = build_model(args)
    tester = BaseTester(model, dataloaders, args)
    tester.test()
    cleanup()


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = f'{args.port}'
    dist.init_process_group(backend='NCCL', init_method='env://', rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
