import os
import argparse

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.tensorboard import SummaryWriter
import clip
from data.prompt_dataset import PromptDataSet
from data.simple_dataset import SimpleDataSet
 
from model.TEDFusion_model import TEDFusion as create_model
from model.TEDFusion_model import HYPERBOLIC_LOSS_MODES, validate_curvature
from scripts.utils import read_data, train_one_epoch, evaluate, create_lr_scheduler
from scripts.training_state import (
    resolve_training_mode, make_schedule_plan, resolve_schedule_plan,
    validate_resume_protocol, EXPERIMENT_PROTOCOL_VERSION,
)
import datetime
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import transforms as T
import random
import numpy as np


TRAIN_SEED = 122345
UPSAMPLE_MODULE_NAMES = ("up4_3", "up3_2", "up2_1", "up2_1_2")


def set_seed(seed):
    """Configure every random source used by this training program."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    """Seed Python and NumPy inside each DataLoader worker."""
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def get_rng_state(train_generator, val_generator):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "train_generator": train_generator.get_state(),
        "val_generator": val_generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state, train_generator, val_generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    train_generator.set_state(state["train_generator"])
    val_generator.set_state(state["val_generator"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def freeze_pretrained_upsamplers(model):
    """Keep the pretrained PixelShuffle filters phase-balanced during fine-tuning."""
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    frozen_parameters = 0
    for module_name in UPSAMPLE_MODULE_NAMES:
        module = getattr(base_model, module_name)
        for parameter in module.parameters():
            parameter.requires_grad = False
            frozen_parameters += parameter.numel()
    return frozen_parameters


@torch.no_grad()
def initialize_pixelshuffle_phases(model):
    """Give all four sub-pixel phases the same from-scratch initialization."""
    initialized_parameters = 0
    for module_name in UPSAMPLE_MODULE_NAMES:
        weight = getattr(model, module_name).body[0].weight
        phase_weight = weight.view(weight.shape[0] // 4, 4, *weight.shape[1:])
        reference_phase = phase_weight[:, :1].clone()
        phase_weight.copy_(reference_phase.expand_as(phase_weight))
        initialized_parameters += weight.numel()
    return initialized_parameters

def main(args):
    checkpoint = None
    checkpoint_args = None
    initial_weights = None
    curvature = getattr(args, "curvature", None)
    requested_loss_mode = getattr(args, "hyperbolic_loss_mode", None)
    args.hyperbolic_loss_mode = "equal" if requested_loss_mode is None else requested_loss_mode
    if args.resume and args.weights:
        raise ValueError("--resume and --weights cannot be combined.")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        validate_resume_protocol(checkpoint)
        checkpoint_args = checkpoint.get("args")
        saved_curvature = checkpoint.get("curvature", 1.0)
        if curvature is not None and curvature != saved_curvature:
            raise ValueError("--resume requires the checkpoint curvature. Use --weights for a new curvature experiment.")
        curvature = saved_curvature
    elif args.weights:
        initial_weights = torch.load(args.weights, map_location="cpu", weights_only=False)
        if curvature is None:
            curvature = initial_weights.get("curvature", 1.0)
    args.curvature = validate_curvature(1.0 if curvature is None else curvature)
    print("TIAM curvature: {}".format(args.curvature))

    scheduler_plan = None
    if checkpoint is not None:
        scheduler_plan = resolve_schedule_plan(
            checkpoint, requested_epochs=args.epochs,
            requested_batch_size=args.batch_size,
            requested_samples_per_epoch=args.samples_per_epoch,
        )
        args.epochs = scheduler_plan["total_epochs"]
        args.batch_size = scheduler_plan["batch_size"]
        args.samples_per_epoch = scheduler_plan["samples_per_epoch"]
        if args.batch_size is None or args.samples_per_epoch is None:
            raise ValueError("Resume checkpoint has incomplete loader settings. Use --weights for a new experiment.")
        saved_args = vars(checkpoint_args) if not isinstance(checkpoint_args, dict) else checkpoint_args
        saved_args = saved_args or {}
        saved_loss_mode = saved_args.get("hyperbolic_loss_mode", "equal")
        if requested_loss_mode is not None and requested_loss_mode != saved_loss_mode:
            raise ValueError("--resume cannot change the hyperbolic loss mode. Use --weights for a new experiment.")
        args.hyperbolic_loss_mode = saved_loss_mode
        saved_cap = saved_args.get("max_val_samples", 0)
        if args.max_val_samples is not None and args.max_val_samples != saved_cap:
            raise ValueError("--resume requires the original validation sample cap. Use --weights for a new experiment.")
        args.max_val_samples = saved_cap
        saved_clip = saved_args.get("grad_clip_norm", 1.0)
        if args.grad_clip_norm is not None and args.grad_clip_norm != saved_clip:
            raise ValueError("--resume cannot change gradient clipping. Use --weights for a new experiment.")
        args.grad_clip_norm = saved_clip
        for name in ("dataset_path", "low_light_path", "over_exposure_path", "ir_low_contrast_path", "ir_noise_path"):
            if getattr(args, name) is None:
                setattr(args, name, saved_args.get(name))
        base_lr = checkpoint["lr_scheduler"]["base_lrs"][0]
        saved_decay = checkpoint["optimizer"]["param_groups"][0]["weight_decay"]
        if args.lr is not None and args.lr != base_lr:
            raise ValueError("--resume cannot change the original base learning rate. Use --weights for a new experiment.")
        if args.weight_decay is not None and args.weight_decay != saved_decay:
            raise ValueError("--resume cannot change weight decay. Use --weights for a new experiment.")
        args.lr, args.weight_decay = base_lr, saved_decay
    else:
        args.epochs = 15 if args.epochs is None else args.epochs
        args.batch_size = 2 if args.batch_size is None else args.batch_size
        args.samples_per_epoch = 800 if args.samples_per_epoch is None else args.samples_per_epoch
        args.max_val_samples = 0 if args.max_val_samples is None else args.max_val_samples
        args.grad_clip_norm = 1.0 if args.grad_clip_norm is None else args.grad_clip_norm
    if args.hyperbolic_loss_mode not in HYPERBOLIC_LOSS_MODES:
        raise ValueError(f"Unknown hyperbolic loss mode: {args.hyperbolic_loss_mode!r}")
    print(f"Hyperbolic loss mode: {args.hyperbolic_loss_mode}")
    for name in ("low_light_path", "over_exposure_path", "ir_low_contrast_path", "ir_noise_path"):
        if getattr(args, name) is None:
            setattr(args, name, "./dataset/train_MSRS")

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    set_seed(TRAIN_SEED)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Using deterministic training seed: {}".format(TRAIN_SEED))

    if args.dataset_path is not None:
        args.low_light_path = args.dataset_path
        args.over_exposure_path = args.dataset_path
        args.ir_low_contrast_path = args.dataset_path
        args.ir_noise_path = args.dataset_path

    if os.path.exists("./experiments") is False:
        os.makedirs("./experiments")

    file_name = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    filefold_path = "./experiments/TEDFusion_train_{}".format(file_name)
    os.makedirs(filefold_path)
    file_img_path = os.path.join(filefold_path, "img")
    os.makedirs(file_img_path)
    file_weights_path = os.path.join(filefold_path, "weights")
    os.makedirs(file_weights_path)
    file_log_path = os.path.join(filefold_path, "log")
    os.makedirs(file_log_path)

    tb_writer = SummaryWriter(log_dir=file_log_path)

    best_val_loss = 1e5
    start_epoch = 0

    print("Loading IVF Fusion and Low-Light Task!")
    if args.low_light_path is not None:
        train_low_light_path_list, val_low_light_path_list = read_data(args.low_light_path)
    else:
        train_low_light_path_list = val_low_light_path_list = None

    print("Loading IVF Fusion and Over-Exposure Task!")
    if args.over_exposure_path is not None:
        train_over_exposure_path_list, val_over_exposure_path_list = read_data(args.over_exposure_path)
    else:
        train_over_exposure_path_list = val_over_exposure_path_list = None

    print("Loading IVF Fusion and ir_low_contrast Task!")
    if args.ir_low_contrast_path is not None:
        train_ir_low_contrast_path_list, val_ir_low_contrast_path_list = read_data(args.ir_low_contrast_path)
    else:
        train_ir_low_contrast_path_list = val_ir_low_contrast_path_list = None

    print("Loading IVF Fusion and ir_noise_path Task!")
    if args.ir_noise_path is not None:
        train_ir_noise_path_list, val_ir_noise_path_list = read_data(args.ir_noise_path)
    else:
        train_ir_noise_path_list = val_ir_noise_path_list = None

    data_transform = {
        "train": T.Compose([T.RandomCrop(96),
                            T.RandomHorizontalFlip(0.5),
                            T.RandomVerticalFlip(0.5),
                            T.ToTensor()]),

        "val": T.Compose([T.ToTensor()])}

    train_dataset = PromptDataSet(train_low_light_path_list=train_low_light_path_list,
                                  val_low_light_path_list=val_low_light_path_list,
                                  train_over_exposure_path_list=train_over_exposure_path_list,
                                  val_over_exposure_path_list=val_over_exposure_path_list,
                                  train_ir_low_contrast_path_list=train_ir_low_contrast_path_list,
                                  val_ir_low_contrast_path_list=val_ir_low_contrast_path_list,
                                  train_ir_noise_path_list=train_ir_noise_path_list,
                                  val_ir_noise_path_list=val_ir_noise_path_list,
                                  phase="train",
                                  transform=data_transform["train"],
                                  samples_per_epoch=args.samples_per_epoch,
                                  max_val_samples=args.max_val_samples)

    val_dataset = PromptDataSet(train_low_light_path_list=train_low_light_path_list,
                                  val_low_light_path_list=val_low_light_path_list,
                                  train_over_exposure_path_list=train_over_exposure_path_list,
                                  val_over_exposure_path_list=val_over_exposure_path_list,
                                  train_ir_low_contrast_path_list=train_ir_low_contrast_path_list,
                                  val_ir_low_contrast_path_list=val_ir_low_contrast_path_list,
                                  train_ir_noise_path_list=train_ir_noise_path_list,
                                  val_ir_noise_path_list=val_ir_noise_path_list,
                                  phase="val",
                                  transform=data_transform["val"],
                                  samples_per_epoch=args.samples_per_epoch,
                                  max_val_samples=args.max_val_samples)

    print("Training draws {} samples per epoch from {} unique image pairs ({} unique dataset slot(s)).".format(
        len(train_dataset), train_dataset.num_unique_pairs, len(train_dataset.task_keys)
    ))
    print("Validation uses {} deterministic image pairs.".format(len(val_dataset)))

    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    print('Using {} dataloader workers every process'.format(nw))

    train_generator = torch.Generator()
    train_generator.manual_seed(TRAIN_SEED)
    val_generator = torch.Generator()
    val_generator.manual_seed(TRAIN_SEED + 1)

    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               pin_memory=True,
                                               num_workers=nw,
                                               collate_fn=train_dataset.collate_fn,
                                               worker_init_fn=seed_worker,
                                               generator=train_generator)

    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=1,
                                             shuffle=False,
                                             pin_memory=True,
                                             num_workers=nw,
                                             collate_fn=val_dataset.collate_fn,
                                             worker_init_fn=seed_worker,
                                             generator=val_generator)

    # model_clip, _ = clip.load("ViT-B/32", device=device)
    model_clip, _ = clip.load("ViT-B/32", device=device, download_root=os.path.dirname(os.path.realpath(__file__)))

    model = create_model(model_clip, curvature=args.curvature).to(device)
    model.hyperbolic_loss_mode = args.hyperbolic_loss_mode

    for param in model.model_clip.parameters():
        param.requires_grad = False

    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
    elif initial_weights is not None:
        print(model.load_state_dict(initial_weights["model"], strict=False))
        del initial_weights
    else:
        initialized_parameters = initialize_pixelshuffle_phases(model)
        print("Checkerboard guard: phase-aligned {:,} PixelShuffle parameters.".format(
            initialized_parameters
        ))

    candidates = [(name, p) for name, p in model.named_parameters()
                  if p.requires_grad or name.endswith(".log_c")]
    upsample_prefixes = tuple(name + "." for name in UPSAMPLE_MODULE_NAMES)
    optimizer_param_counts = {
        "unfrozen": len(candidates),
        "frozen": sum(not name.startswith(upsample_prefixes) for name, _ in candidates),
    }
    training_state = resolve_training_mode(
        checkpoint, initial_weights=bool(args.weights),
        train_upsamplers=args.train_upsamplers,
        optimizer_param_counts=optimizer_param_counts,
    )
    is_finetuning = training_state["fine_tuning"]
    if training_state["freeze_upsamplers"]:
        frozen_parameters = freeze_pretrained_upsamplers(model)
        print("Fine-tuning guard: froze {:,} pretrained PixelShuffle-convolution parameters.".format(
            frozen_parameters
        ))

    if args.use_dp == True:
        model = torch.nn.DataParallel(model).cuda()

    # Fixed log_c entries retain their positions in legacy optimizer checkpoints.
    pg = [p for name, p in model.named_parameters() if p.requires_grad or name.endswith(".log_c")]
    learning_rate = args.lr
    if learning_rate is None:
        learning_rate = 2e-5 if is_finetuning else 1e-4
    weight_decay = args.weight_decay
    if weight_decay is None:
        weight_decay = 1e-4 if is_finetuning else 5e-2
    optimizer = optim.AdamW(pg, lr=learning_rate, weight_decay=weight_decay)
    if checkpoint is not None:
        scheduler_plan = resolve_schedule_plan(
            checkpoint, requested_steps_per_epoch=len(train_loader),
            requested_epochs=args.epochs, requested_batch_size=args.batch_size,
            requested_samples_per_epoch=args.samples_per_epoch,
        )
    else:
        scheduler_plan = make_schedule_plan(
            len(train_loader), args.epochs, batch_size=args.batch_size,
            samples_per_epoch=args.samples_per_epoch,
        )
    lr_scheduler = create_lr_scheduler(
        optimizer, len(train_loader), args.epochs, plan=scheduler_plan
    )

    if checkpoint is not None:
        checkpoint_seed = checkpoint.get("seed", getattr(checkpoint.get("args"), "seed", None))
        if checkpoint_seed is not None and checkpoint_seed != TRAIN_SEED:
            raise ValueError(
                "The checkpoint seed ({}) does not match TRAIN_SEED ({})."
                .format(checkpoint_seed, TRAIN_SEED)
            )
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        if "rng_state" in checkpoint:
            set_rng_state(checkpoint["rng_state"], train_generator, val_generator)
        else:
            print("WARNING: checkpoint has no RNG state; resumed training cannot be exactly reproduced.")

    print("Optimizer: AdamW(current_lr={}, base_lr={}, weight_decay={})".format(
        optimizer.param_groups[0]["lr"], lr_scheduler.base_lrs[0], optimizer.param_groups[0]["weight_decay"]
    ))

    for epoch in range(start_epoch, args.epochs):
        # train
        train_loss, train_ssim_loss, train_max_loss, train_color_loss, train_text_loss, train_semantic_loss,train_hyperbolic_loss, lr = train_one_epoch(model=model,
                                              model_clip=model_clip,
                                                optimizer=optimizer,
                                                data_loader=train_loader,
                                                lr_scheduler=lr_scheduler,
                                                device=device,
                                                epoch=epoch,
                                                grad_clip_norm=args.grad_clip_norm)

        tb_writer.add_scalar("train_total_loss", train_loss, epoch)
        tb_writer.add_scalar("train_ssim_loss", train_ssim_loss, epoch)
        tb_writer.add_scalar("train_max_loss", train_max_loss, epoch)
        tb_writer.add_scalar("train_color_loss", train_color_loss, epoch)
        tb_writer.add_scalar("train_text_loss", train_text_loss, epoch)
        tb_writer.add_scalar("train_semantic_loss", train_semantic_loss, epoch)
        tb_writer.add_scalar("train_hyperbolic_loss", train_hyperbolic_loss, epoch)

        if epoch % args.val_every_epcho == 0 and epoch != 0:
            val_loss, val_ssim_loss, val_max_loss, val_color_loss, val_text_loss, val_semantic_loss, val_hyperbolic_loss = evaluate(model=model,
                                         data_loader=val_loader,
                                         device=device,
                                         epoch=epoch, lr=lr, filefold_path=file_img_path)

            tb_writer.add_scalar("val_total_loss", val_loss, epoch)
            tb_writer.add_scalar("val_ssim_loss", val_ssim_loss, epoch)
            tb_writer.add_scalar("val_max_loss", val_max_loss, epoch)
            tb_writer.add_scalar("val_color_loss", val_color_loss, epoch)
            tb_writer.add_scalar("val_text_loss", val_text_loss, epoch)
            tb_writer.add_scalar("val_semantic_loss", val_semantic_loss, epoch)
            tb_writer.add_scalar("val_hyperbolic_loss", val_hyperbolic_loss, epoch)

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss

            model_state = model.module.state_dict() if args.use_dp == True else model.state_dict()
            save_file = {
                "model": model_state,
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "epoch": epoch,
                "args": args,
                "curvature": args.curvature,
                "seed": TRAIN_SEED,
                "best_val_loss": best_val_loss,
                "rng_state": get_rng_state(train_generator, val_generator),
                "training_state": training_state,
                "scheduler_plan": scheduler_plan,
                "experiment_protocol_version": EXPERIMENT_PROTOCOL_VERSION,
            }

            if is_best:
                torch.save(save_file, file_weights_path + "/" + "checkpoint.pth")

            torch.save(save_file, file_weights_path + "/" + "checkpoint_lastest.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--epochs', type=int, default=None, help='total epochs (fresh: 15; resume: restore original plan)')

    # set the appropriate batch-size value for your device
    # parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=None, help='batch size (fresh: 2; resume: restore saved value)')
    parser.add_argument('--lr', type=float, default=None,
                        help='learning rate (default: 2e-5 for fine-tuning, 1e-4 from scratch)')
    parser.add_argument('--weight_decay', type=float, default=None,
                        help='AdamW weight decay (default: 1e-4 for fine-tuning, 5e-2 from scratch)')
    parser.add_argument('--grad_clip_norm', type=float, default=None,
                        help='clip gradient norm to stabilize fine-tuning; <=0 disables it')
    parser.add_argument('--samples_per_epoch', type=int, default=None,
                        help='random training pairs drawn per epoch; 800 matches the original small-MSRS run')
    parser.add_argument('--max_val_samples', type=int, default=None,
                        help='validation cap (fresh default: 0=all; positive: balanced coverage across tasks)')
    parser.add_argument('--curvature', type=float, default=None,
                        help='fixed TIAM curvature (defaults to the checkpoint value or 1.0)')
    parser.add_argument('--hyperbolic-loss-mode', choices=HYPERBOLIC_LOSS_MODES, default=None,
                        help='distance weighting (fresh default: equal; resume: restore saved mode)')

    parser.add_argument('--dataset_path', type=str, default=None,
                        help='set one dataset root for all four task slots')
    parser.add_argument('--low_light_path', type=str, default=None)
    parser.add_argument('--over_exposure_path', type=str, default=None)
    parser.add_argument('--ir_low_contrast_path', type=str, default=None)
    parser.add_argument('--ir_noise_path', type=str, default=None)

    parser.add_argument('--weights', type=str, default='',
                        help='trusted local checkpoint for initial weights')
    parser.add_argument('--train_upsamplers', action='store_true', default=None,
                        help='also update PixelShuffle convolutions when fine-tuning (not recommended for MSRS)')
    parser.add_argument('--val_every_epcho', type=int, default=2, help='val every epcho')
    parser.add_argument('--resume', default='', help='resume from a trusted local checkpoint')
    parser.add_argument('--use_dp', default = False, help='use dp-multigpus')
    parser.add_argument('--device', default='cuda', help='device (i.e. cuda or cpu)')
    parser.add_argument('--gpu_id', default='0', help='device id (i.e. 0, 1, 2 or 3)')

    opt = parser.parse_args()

    main(opt)
