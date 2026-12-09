# @Time   : 2022/2/13
# @Author : Hui Yu
# @Email  : ishyu@outlook.com

import csv
import json
import os
from contextlib import nullcontext
from time import perf_counter
import torch
import argparse
import numpy as np

from sasrec_original import OriginalSASRec, OriginalSASRecTrainer
from utils import sequential_data_list, session_based_data_list
from models import FMLPRecModel
from trainers import FMLPRecTrainer
from utils import EarlyStopping, check_path, set_seed, get_local_time, get_seq_dic, get_dataloder, get_rating_matrix

def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data/", type=str)
    parser.add_argument("--output_dir", default="output/", type=str)
    parser.add_argument("--data_name", default="Beauty", type=str)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--do_eval", action="store_true")
    mode.add_argument("--validation_only", action="store_true",
                      help="train, save the best validation checkpoint, and skip test evaluation")
    parser.add_argument("--load_model", default=None, type=str)

    # model args
    parser.add_argument("--model_name", default="FMLPRec", type=str,
                        help="use sasrec_original or causal_fft for all-position next-item training")
    parser.add_argument("--hidden_size", default=64, type=int, help="hidden size of model")
    parser.add_argument("--num_hidden_layers", default=2, type=int, help="number of filter-enhanced blocks")
    parser.add_argument("--num_attention_heads", default=2, type=int)
    parser.add_argument("--hidden_act", default="gelu", type=str) # gelu relu
    parser.add_argument("--attention_probs_dropout_prob", default=0.5, type=float)
    parser.add_argument("--hidden_dropout_prob", default=0.5, type=float)
    parser.add_argument("--initializer_range", default=0.02, type=float)
    parser.add_argument("--max_seq_length", default=50, type=int)
    parser.add_argument("--no_filters", action="store_true", help="if no filters, filter layers transform to self-attention")

    parser.add_argument("--time_mode", choices=("none", "gap", "gap_concat", "grid"), default="none")
    parser.add_argument("--profile_mps", action="store_true", help="sample MPS memory during the run")
    parser.add_argument("--decay_half_life_days", type=float, help="RMS-normalized input decay half-life in days")
    parser.add_argument("--grid_days", type=int, default=7, help="days in each calendar bin")

    # train args
    parser.add_argument("--lr", default=0.001, type=float, help="learning rate of adam")
    parser.add_argument("--batch_size", default=256, type=int, help="number of batch_size")
    parser.add_argument("--epochs", default=200, type=int, help="number of epochs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--no_cuda", action="store_true", help="force CPU (legacy option)")
    parser.add_argument("--log_freq", default=1, type=int, help="per epoch print res")
    parser.add_argument("--full_sort", action="store_true")
    parser.add_argument("--patience", default=10, type=int, help="how long to wait after last time validation loss improved")

    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--weight_decay", default=0.0, type=float, help="weight_decay of adam")
    parser.add_argument("--adam_beta1", default=0.9, type=float, help="adam first beta value")
    parser.add_argument("--adam_beta2", default=0.999, type=float, help="adam second beta value")
    parser.add_argument("--gpu_id", default="0", type=str, help="gpu_id")
    parser.add_argument("--variance", default=5, type=float)

    return parser


def synchronize_device(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def measure_phase(path, trainer, phase, epoch, samples, run, **kwargs):
    device = trainer.device.type
    synchronize_device(device)
    start = perf_counter()
    result = run(epoch, **kwargs)
    synchronize_device(device)
    seconds = perf_counter() - start
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as stream:
        writer = csv.writer(stream)
        if new_file:
            writer.writerow(["epoch_index", "phase", "device", "samples", "seconds", "samples_per_second"])
        writer.writerow([epoch, phase, device, samples, f"{seconds:.6f}", f"{samples / seconds:.2f}"])
    return result


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.do_eval and not args.load_model:
        parser.error("--do_eval requires --load_model (checkpoint name without .pt)")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.data_name not in sequential_data_list + session_based_data_list:
        parser.error(f"unknown dataset: {args.data_name}")

    if args.model_name == "drift_adaptive" and (args.no_filters or args.time_mode != "none" or args.decay_half_life_days is not None):
        parser.error("drift_adaptive uses item IDs and the original frequency blocks")

    if args.model_name in ("sasrec_original", "causal_fft"):
        if args.no_filters or args.time_mode != "none" or args.decay_half_life_days is not None:
            parser.error(f"{args.model_name} requires plain item sequences")
        if args.data_name not in sequential_data_list:
            parser.error(f"{args.model_name} requires a sequential dataset with leave-two-out histories")
        if args.model_name == "sasrec_original" and (args.num_attention_heads < 1 or args.hidden_size < 1 or args.hidden_size % args.num_attention_heads):
            parser.error("hidden_size must be positive and divisible by num_attention_heads")

    if args.time_mode != "none" and (args.data_name not in ("Toys_and_Games", "Beauty") or args.no_filters):
        parser.error("time experiments require Toys_and_Games or Beauty and learnable filters")
    if args.decay_half_life_days is not None:
        if not (np.isfinite(args.decay_half_life_days) and args.decay_half_life_days > 0):
            parser.error("--decay_half_life_days must be finite and positive")
        if args.data_name not in ("Toys_and_Games", "Beauty") or args.no_filters or args.time_mode not in ("none", "gap"):
            parser.error("decay requires Toys or Beauty learnable filters with time_mode none or gap")
    if args.grid_days < 1:
        parser.error("--grid_days must be positive")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    if args.no_cuda:
        if args.device not in ("auto", "cpu"):
            parser.error("--no_cuda conflicts with an explicit GPU device")
        args.device = "cpu"
    if args.device == "auto":
        args.device = "cpu"
        if torch.cuda.is_available():
            args.device = "cuda"
        elif torch.backends.mps.is_available():
            args.device = "mps"
    elif args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this Python process")
    elif args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python process")

    if args.profile_mps and args.device != "mps":
        parser.error("--profile_mps requires MPS")
    run_experiment(args)


def run_experiment(args):
    print(f"Training device: {args.device}", flush=True)
    set_seed(args.seed)
    check_path(args.output_dir)

    seq_dic, max_item = get_seq_dic(args)

    args.item_size = max_item + 1

    # save model args
    cur_time = get_local_time()
    if args.no_filters:
        args.model_name = "SASRec"
    args_str = f'{args.model_name}-{args.data_name}-{cur_time}'
    if args.time_mode != "none":
        variant = f"grid{args.grid_days}d" if args.time_mode == "grid" else args.time_mode
        args_str += f"-{variant}"
    if args.decay_half_life_days is not None:
        args_str += f"-decay{args.decay_half_life_days:g}d"
    args_str += f"-seed{args.seed}"
    args.log_file = os.path.join(args.output_dir, args_str + '.txt')
    print(str(args))
    with open(args.log_file, 'a') as f:
        f.write(str(args) + '\n')

    # save model
    args.checkpoint_path = os.path.join(args.output_dir, args_str + '.pt')

    monitor = nullcontext()
    memory_path = os.path.join(args.output_dir, args_str + "-memory.json")
    if args.profile_mps:
        from mps_memory import sample_mps_memory
        monitor = sample_mps_memory(memory_path)
    with monitor:
        train_and_evaluate(args, seq_dic, max_item, args_str)


def train_and_evaluate(args, seq_dic, max_item, args_str):
    train_dataloader, eval_dataloader, test_dataloader = get_dataloder(args,seq_dic)

    timing_file = os.path.join(args.output_dir, args_str + "-timing.csv")
    if args.model_name == "sasrec_original":
        model = OriginalSASRec(args)
        trainer_class = OriginalSASRecTrainer
    else:
        model = FMLPRecModel(args)
        trainer_class = OriginalSASRecTrainer if args.model_name == "causal_fft" else FMLPRecTrainer
    trainer = trainer_class(model, train_dataloader, eval_dataloader, test_dataloader, args)

    if args.full_sort:
        args.valid_rating_matrix, args.test_rating_matrix = get_rating_matrix(args.data_name, seq_dic, max_item)

    if args.do_eval:
        args.checkpoint_path = os.path.join(args.output_dir, args.load_model + '.pt')
        trainer.load(args.checkpoint_path)
        print(f"Load model from {args.checkpoint_path} for test!")
        scores, result_info = measure_phase(timing_file, trainer, "test", 0, len(test_dataloader.dataset),
                                            trainer.test, full_sort=args.full_sort)

    else:
        early_stopping = EarlyStopping(args.checkpoint_path, patience=args.patience, verbose=True)
        for epoch in range(args.epochs):
            measure_phase(timing_file, trainer, "train", epoch, len(train_dataloader.dataset), trainer.train)
            scores, _ = measure_phase(timing_file, trainer, "valid", epoch, len(eval_dataloader.dataset),
                                      trainer.valid, full_sort=args.full_sort and args.model_name not in ("sasrec_original", "causal_fft"))
            # evaluate on MRR
            early_stopping(np.array(scores[-1:]), trainer.model)
            if early_stopping.counter == 0:
                best_epoch = epoch + 1
            if early_stopping.early_stop:
                print("Early stopping")
                break

        if args.validation_only or args.profile_mps:
            summary = {"checkpoint": args_str, "epochs": epoch + 1, "best_epoch": best_epoch,
                       "best_validation_score": float(early_stopping.best_score[0])}
            with open(os.path.join(args.output_dir, args_str + "-validation.json"), "w") as stream:
                json.dump(summary, stream, indent=2)
            if args.validation_only:
                return
        print("Test ranking:", "full catalog" if args.full_sort else "target + 99 negatives")
        # load the best model
        trainer.load(args.checkpoint_path)
        scores, result_info = measure_phase(timing_file, trainer, "test", 0, len(test_dataloader.dataset),
                                                trainer.test, full_sort=args.full_sort)

    print(args_str)
    print(result_info)
    with open(args.log_file, 'a') as f:
        f.write(args_str + '\n')
        f.write(result_info + '\n')

if __name__ == "__main__":
    main()
