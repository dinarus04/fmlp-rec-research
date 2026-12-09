# @Time   : 2022/2/13
# @Author : Hui Yu
# @Email  : ishyu@outlook.com

import os
import torch
import argparse
import numpy as np
import json
import time

from models import FMLPRecModel
from trainers import FMLPRecTrainer
from utils import EarlyStopping, check_path, set_seed, get_local_time, get_seq_dic, get_dataloder, get_rating_matrix

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data/", type=str)
    parser.add_argument("--output_dir", default="output/", type=str)
    parser.add_argument("--data_name", default="Beauty", type=str)
    parser.add_argument("--do_eval", action="store_true")
    parser.add_argument("--load_model", default=None, type=str)

    # model args
    parser.add_argument("--model_name", default="FMLPRec", type=str)
    parser.add_argument("--hidden_size", default=64, type=int, help="hidden size of model")
    parser.add_argument("--num_hidden_layers", default=2, type=int, help="number of filter-enhanced blocks")
    parser.add_argument("--num_attention_heads", default=2, type=int)
    parser.add_argument("--hidden_act", default="gelu", type=str) # gelu relu
    parser.add_argument("--attention_probs_dropout_prob", default=0.5, type=float)
    parser.add_argument("--hidden_dropout_prob", default=0.5, type=float)
    parser.add_argument("--initializer_range", default=0.02, type=float)
    parser.add_argument("--max_seq_length", default=50, type=int)
    parser.add_argument("--no_filters", action="store_true", help="if no filters, filter layers transform to self-attention")
    parser.add_argument("--filter_type", choices=['learnable', 'lowpass', 'highpass', 'bandstop', 'butterworth', 'chebyshev1', 'chebyshev2', 'gaussian'],
                        default='learnable', help='filter used in FMLP-Rec blocks')
    parser.add_argument('--filter_order', type=int, default=4, help='Butterworth/Chebyshev filter order (1–16)')
    parser.add_argument('--filter_cutoff', type=float, default=0.5, help='normalized frequency, 1 is Nyquist')
    parser.add_argument('--filter_ripple', type=float, default=1.0, help='Chebyshev I passband ripple in dB')
    parser.add_argument('--filter_stop_attenuation', type=float, default=20.0,
                        help='Chebyshev II stopband attenuation in dB')
    parser.add_argument('--soft_popularity_gate', action='store_true',
                        help='FMLP with three popularity-conditioned learnable filters per block')
    parser.add_argument('--gate_loss_weight', type=float, default=0.1,
                        help='weight of auxiliary popularity classification loss')

    # train args
    parser.add_argument("--lr", default=0.001, type=float, help="learning rate of adam")
    parser.add_argument("--batch_size", default=256, type=int, help="number of batch_size")
    parser.add_argument("--epochs", default=200, type=int, help="number of epochs")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"],
                        help="compute device (auto prefers CUDA, then MPS, then CPU)")
    parser.add_argument("--log_freq", default=1, type=int, help="per epoch print res")
    parser.add_argument("--full_sort", action="store_true")
    parser.add_argument("--patience", default=10, type=int, help="how long to wait after last time validation loss improved")
    parser.add_argument("--fixed_epochs", action="store_true", help="disable early stopping")
    parser.add_argument("--metrics_file", default=None, help="write experiment measurements as JSON")
    parser.add_argument("--measure_memory", action="store_true", help="sample MPS memory during training")
    parser.add_argument("--no_save_model", action="store_true", help="keep best model only in memory")

    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--weight_decay", default=0.0, type=float, help="weight_decay of adam")
    parser.add_argument("--adam_beta1", default=0.9, type=float, help="adam first beta value")
    parser.add_argument("--adam_beta2", default=0.999, type=float, help="adam second beta value")
    parser.add_argument("--gpu_id", default="0", type=str, help="gpu_id")
    parser.add_argument("--variance", default=5, type=float)

    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be at least 1')
    if args.no_filters and args.filter_type != 'learnable':
        parser.error('--filter_type cannot be combined with --no_filters')
    if args.soft_popularity_gate and (args.no_filters or args.filter_type != 'learnable'):
        parser.error('--soft_popularity_gate requires FMLP with --filter_type learnable')
    if not np.isfinite(args.gate_loss_weight) or args.gate_loss_weight <= 0:
        parser.error('--gate_loss_weight must be positive and finite')
    if not 1 <= args.filter_order <= 16:
        parser.error('--filter_order must be between 1 and 16')
    if not 0 < args.filter_cutoff < 1:
        parser.error('--filter_cutoff must be strictly between 0 and 1')
    if not np.isfinite(args.filter_ripple) or args.filter_ripple <= 0:
        parser.error('--filter_ripple must be a positive finite number')
    if not np.isfinite(args.filter_stop_attenuation) or args.filter_stop_attenuation <= 0:
        parser.error('--filter_stop_attenuation must be a positive finite number')

    set_seed(args.seed)
    check_path(args.output_dir)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    cuda_available = torch.cuda.is_available() and not args.no_cuda
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if args.device == "auto":
        args.device = "cuda" if cuda_available else "mps" if mps_available else "cpu"
    elif args.device == "cuda" and not cuda_available:
        parser.error("CUDA is unavailable or disabled by --no_cuda")
    elif args.device == "mps" and not mps_available:
        parser.error("MPS is unavailable in this PyTorch or macOS environment")
    args.cuda_condition = args.device == "cuda"
    if args.measure_memory and args.device != "mps":
        parser.error("--measure_memory requires --device mps")
    print(f"Using device: {args.device}")

    seq_dic, max_item = get_seq_dic(args)

    args.item_size = max_item + 1
    if args.soft_popularity_gate:
        # This routing protocol is defined for per-user sequential datasets.
        if 'sample_seq' not in seq_dic:
            parser.error('--soft_popularity_gate currently supports sequential user datasets only')
        counts = np.zeros(args.item_size, dtype=np.int64)
        for seq in seq_dic['user_seq']:
            np.add.at(counts, seq[:-2], 1)
        log_popularity = np.log1p(counts).astype(np.float32)
        scores = [float(log_popularity[seq[:-2][-args.max_seq_length:]].mean())
                  for seq in seq_dic['user_seq'] if seq[:-2]]
        if not scores:
            parser.error('popularity routing needs non-empty training histories')
        thresholds = np.quantile(scores, [0.2, 0.8]).astype(np.float32)
        args.item_log_popularity = log_popularity
        args.popularity_thresholds = thresholds
        print(f'Popularity gate thresholds (20%, 80%): {thresholds.tolist()}')

    # save model args
    cur_time = get_local_time()
    if args.no_filters:
        args.model_name = "SASRec"
    elif args.soft_popularity_gate:
        args.model_name = 'FMLPRec-softpop'
    elif args.filter_type != 'learnable':
        args.model_name = 'FMLPRec-' + args.filter_type
    args_str = f'{args.model_name}-{args.data_name}-{cur_time}'
    args.log_file = os.path.join(args.output_dir, args_str + '.txt')
    # Avoid printing the per-item lookup array in every run log.
    printable_args = vars(args).copy()
    printable_args.pop('item_log_popularity', None)
    if args.soft_popularity_gate:
        printable_args['popularity_thresholds'] = args.popularity_thresholds.tolist()
    printable_args = argparse.Namespace(**printable_args)
    print(str(printable_args))
    with open(args.log_file, 'a') as f:
        f.write(str(printable_args) + '\n')

    # save model
    args.checkpoint_path = os.path.join(args.output_dir, args_str + '.pt')

    train_dataloader, eval_dataloader, test_dataloader = get_dataloder(args,seq_dic)

    model = FMLPRecModel(args=args)
    trainer = FMLPRecTrainer(model, train_dataloader, eval_dataloader,
                              test_dataloader, args)

    if args.full_sort:
        args.valid_rating_matrix, args.test_rating_matrix = get_rating_matrix(args.data_name, seq_dic, max_item)

    if args.do_eval:
        if args.load_model is None:
            print(f"No model input!")
            exit(0)
        else:
            args.checkpoint_path = os.path.join(args.output_dir, args.load_model + '.pt')
            trainer.load(args.checkpoint_path)
            print(f"Load model from {args.checkpoint_path} for test!")
            scores, result_info = trainer.test(0, full_sort=args.full_sort)

    else:
        early_stopping = EarlyStopping(None if args.no_save_model else args.checkpoint_path,
                                       patience=args.patience, verbose=True)
        measurements = []
        best_epoch = None
        best_score = float('-inf')
        def synchronize():
            if trainer.device.type == 'mps':
                torch.mps.synchronize()
            elif trainer.device.type == 'cuda':
                torch.cuda.synchronize()

        for epoch in range(args.epochs):
            synchronize()
            start = time.perf_counter()
            trainer.train(epoch)
            synchronize()
            train_seconds = time.perf_counter() - start
            start = time.perf_counter()
            scores, _ = trainer.valid(epoch, full_sort=args.full_sort)
            synchronize()
            validation_seconds = time.perf_counter() - start
            if scores[-1] > best_score:
                best_score, best_epoch = scores[-1], epoch + 1
            measurements.append({'epoch': epoch + 1, 'train_seconds': train_seconds,
                                 'validation_seconds': validation_seconds,
                                 'validation_score': float(scores[-1])})
            if args.measure_memory:
                measurements[-1]['mps_memory_sampled_max_bytes'] = trainer.memory_sampled_max
                print('Sampled MPS memory (MiB): tensors={:.1f}, driver={:.1f}'.format(
                    trainer.memory_sampled_max['tensor_allocated'] / 2**20,
                    trainer.memory_sampled_max['driver_allocated'] / 2**20))
            # evaluate on MRR
            early_stopping(np.array(scores[-1:]), trainer.model)
            if early_stopping.early_stop and not args.fixed_epochs:
                print("Early stopping")
                break

        print("---------------Sample 99 results---------------")
        # load the best model
        best_state = (early_stopping.best_state_dict if args.no_save_model else
                      torch.load(args.checkpoint_path, map_location=trainer.device))
        trainer.model.load_state_dict(best_state)
        synchronize()
        start = time.perf_counter()
        scores, result_info = trainer.test(0, full_sort=args.full_sort)
        synchronize()
        test_seconds = time.perf_counter() - start
        if args.metrics_file:
            labels = (['HIT@5', 'NDCG@5', 'HIT@10', 'NDCG@10', 'HIT@20', 'NDCG@20'] if args.full_sort
                      else ['HIT@1', 'NDCG@1', 'HIT@5', 'NDCG@5', 'HIT@10', 'NDCG@10', 'MRR'])
            result = {'model': args.model_name, 'filter_type': None if args.no_filters else args.filter_type,
                      'soft_popularity_gate': args.soft_popularity_gate,
                      'gate_loss_weight': args.gate_loss_weight if args.soft_popularity_gate else None,
                      'popularity_thresholds': args.popularity_thresholds.tolist() if args.soft_popularity_gate else None,
                      'filter_order': args.filter_order if args.filter_type in ('butterworth', 'chebyshev1', 'chebyshev2') else None,
                      'filter_cutoff': args.filter_cutoff if args.filter_type in ('butterworth', 'chebyshev1', 'chebyshev2', 'gaussian') else None,
                      'filter_ripple_db': args.filter_ripple if args.filter_type == 'chebyshev1' else None,
                      'filter_stop_attenuation_db': args.filter_stop_attenuation if args.filter_type == 'chebyshev2' else None,
                      'seed': args.seed, 'device': str(trainer.device),
                      'torch_version': torch.__version__, 'parameters': sum(p.numel() for p in trainer.model.parameters()),
                      'checkpoint': None if args.no_save_model else args.checkpoint_path,
                      'epochs': measurements, 'best_epoch': best_epoch,
                      'validation_metric': 'NDCG@20' if args.full_sort else 'MRR',
                      'test_seconds': test_seconds, 'test_metrics': dict(zip(labels, map(float, scores)))}
            with open(args.metrics_file, 'w') as f:
                json.dump(result, f, indent=2)

    print(args_str)
    print(result_info)
    with open(args.log_file, 'a') as f:
        f.write(args_str + '\n')
        f.write(result_info + '\n')

main()
