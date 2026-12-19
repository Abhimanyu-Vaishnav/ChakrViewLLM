"""NR-097 Controlled Training Configuration."""
NR097_CONFIG = {
    "run_name": "nr097",
    "init_ckpt": "checkpoints/nr092/chakr_38m_nr092_ep3.pt",
    "train_data": "data/sft/nr097/train.jsonl",
    "val_data": "data/sft/nr097/validation.jsonl",
    "ckpt_dir": "checkpoints/nr097",
    "log_dir": "logs/nr097",
    "lr": 2e-5,
    "micro_batch_size": 2,
    "grad_accum": 8,
    "max_epochs": 3,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "lambda_gate": 0.5,
    "lambda_attn": 0.5,
    "seed": 9797,
}
