"""NR-092 Configuration."""
NR092_CONFIG = {
    "run_name": "nr092",
    "init_ckpt": "checkpoints/nr089/chakr_38m_nr089_best.pt",
    "train_data": "data/sft/nr092/train.jsonl",
    "val_data": "data/sft/nr092/validation.jsonl",
    "ckpt_dir": "checkpoints/nr092",
    "log_dir": "logs/nr092",
    "lr": 2e-5,
    "micro_batch_size": 2,
    "grad_accum": 8,
    "max_epochs": 3,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "lambda_gate": 0.5,
    "lambda_attn": 0.5,
    "seed": 9292,
}
