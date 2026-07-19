"""GyanaChat configuration."""

from dataclasses import dataclass


@dataclass
class GyanaConfig:
    # Model
    vocab_size: int = None  # set from data
    block_size: int = 256   # context length
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.2
    bias: bool = False

    # Training
    batch_size: int = 16
    learning_rate: float = 1e-3
    max_iters: int = 5000
    warmup_iters: int = 200
    lr_decay_iters: int = 5000
    min_lr: float = 1e-4
    grad_clip: float = 1.0

    # Evaluation
    eval_interval: int = 500
    eval_iters: int = 200

    # System
    device: str = "cpu"
    compile: bool = False  # torch.compile — often slower on CPU

    # Chat tokens (added to vocab automatically)
    user_token: str = "<|user|>"
    assistant_token: str = "<|assistant|>"
    end_token: str = "<|end|>"
