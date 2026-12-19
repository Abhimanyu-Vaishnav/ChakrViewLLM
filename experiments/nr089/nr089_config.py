"""NR-089 Configuration."""
NR089_CONFIG = {
    "init_ckpt": "experiments/nr084/checkpoints/chakr_38m_nr084_best.pt",
    "train_data": "data/sft/nr089/train.jsonl",
    "val_data": "data/sft/nr089/validation.jsonl",
    "ckpt_dir": "checkpoints/nr089",
    "log_dir": "logs/nr089",
    "lr": 1e-5,
    "micro_batch_size": 2,
    "grad_accum": 8,
    "max_epochs": 4,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "lambda_gate": 0.5,
    "lambda_attn": 0.5,
    "seed": 8989,
}
