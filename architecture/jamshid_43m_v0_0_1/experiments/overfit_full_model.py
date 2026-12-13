
import random
import time

import torch
import torch.nn as nn

from jamshid_43m_v0_0_1.config import JamshidConfig
from jamshid_43m_v0_0_1.model import JamshidModel


# ============================================================
# 1. Reproducibility
# ============================================================

SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. Experiment configuration
# ============================================================

BATCH_SIZE = 4
SEQUENCE_LENGTH = 32

TRAINING_STEPS = 100
LEARNING_RATE = 3e-4

LOG_INTERVAL = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if DEVICE.type != "cuda":
    raise RuntimeError(
        "This experiment requires CUDA."
    )


# ============================================================
# 3. Generate synthetic dataset
# ============================================================

def create_dataset():
    """
    Create four deterministic token sequences.

    Each sequence follows:

        next_token = (current_token + 7) % VOCAB_SIZE

    Every sequence has a different starting token.
    """

    starts = [3, 17, 29, 41]

    sequences = []

    for start in starts:
        sequence = [
            (start + position * 7) % 32768
            for position in range(SEQUENCE_LENGTH)
        ]

        sequences.append(sequence)

    return torch.tensor(
        sequences,
        dtype=torch.long,
        device=DEVICE,
    )


# ============================================================
# 4. Model configuration
# ============================================================

config = JamshidConfig()

assert config.parameter_count == 42_904_512

model = JamshidModel(config).to(DEVICE)

actual_parameters = model.get_num_parameters()

assert actual_parameters == config.parameter_count

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0,
)


# ============================================================
# 5. Prepare dataset
# ============================================================

input_ids = create_dataset()
labels = input_ids.clone()


# ============================================================
# 6. GPU memory monitoring
# ============================================================

torch.cuda.synchronize()

torch.cuda.reset_peak_memory_stats(DEVICE)

initial_allocated = torch.cuda.memory_allocated(DEVICE)


# ============================================================
# 7. Initial evaluation
# ============================================================

model.eval()

with torch.no_grad():
    initial_output = model(
        input_ids,
        labels=labels,
    )

    initial_loss = initial_output["loss"].item()

if not torch.isfinite(initial_output["loss"]):
    raise RuntimeError("Initial loss is not finite.")


# ============================================================
# 8. Training
# ============================================================

print("=" * 65)
print("JAMSHID 43M - FULL MODEL OVERFITTING TEST")
print("=" * 65)

print("Device:", torch.cuda.get_device_name(DEVICE))
print("Precision: FP32")
print("Parameters:", actual_parameters)
print("Dataset shape:", tuple(input_ids.shape))
print("Training steps:", TRAINING_STEPS)
print("Learning rate:", LEARNING_RATE)

print("-" * 65)

print(f"Initial loss: {initial_loss:.6f}")

print("-" * 65)

model.train()

loss_history = []

start_time = time.perf_counter()

for step in range(1, TRAINING_STEPS + 1):

    optimizer.zero_grad(set_to_none=True)

    output = model(
        input_ids,
        labels=labels,
    )

    loss = output["loss"]

    if not torch.isfinite(loss):
        raise RuntimeError(
            f"Non-finite loss at step {step}"
        )

    loss.backward()

    grad_norm = nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    if not torch.isfinite(grad_norm):
        raise RuntimeError(
            f"Non-finite gradient at step {step}"
        )

    optimizer.step()

    loss_value = loss.item()

    loss_history.append(loss_value)

    if step == 1 or step % LOG_INTERVAL == 0:

        torch.cuda.synchronize()

        print(
            f"Step {step:03d}/{TRAINING_STEPS} | "
            f"Loss: {loss_value:.6f} | "
            f"Grad Norm: {grad_norm.item():.4f}"
        )


torch.cuda.synchronize()

training_time = time.perf_counter() - start_time


# ============================================================
# 9. Final evaluation
# ============================================================

model.eval()

with torch.no_grad():

    final_output = model(
        input_ids,
        labels=labels,
    )

    final_loss = final_output["loss"].item()

    predictions = final_output["logits"][:, :-1, :].argmax(
        dim=-1
    )

    targets = labels[:, 1:]

    accuracy = (
        predictions == targets
    ).float().mean().item()


# ============================================================
# 10. GPU memory statistics
# ============================================================

peak_allocated = torch.cuda.max_memory_allocated(DEVICE)

peak_reserved = torch.cuda.max_memory_reserved(DEVICE)

allocated_mb = peak_allocated / (1024 ** 2)
reserved_mb = peak_reserved / (1024 ** 2)

initial_mb = initial_allocated / (1024 ** 2)


# ============================================================
# 11. Results
# ============================================================

print("=" * 65)
print("FINAL RESULTS")
print("=" * 65)

print(f"Initial loss       : {initial_loss:.6f}")
print(f"Final loss         : {final_loss:.6f}")
print(f"Accuracy           : {accuracy * 100:.2f}%")

print("-" * 65)

print(f"Training time      : {training_time:.2f} seconds")
print(f"Average step time  : {training_time / TRAINING_STEPS:.4f} seconds")

print("-" * 65)

print(f"Initial VRAM       : {initial_mb:.2f} MB")
print(f"Peak allocated VRAM: {allocated_mb:.2f} MB")
print(f"Peak reserved VRAM : {reserved_mb:.2f} MB")

print("-" * 65)

if final_loss < initial_loss:
    print("RESULT: LOSS DECREASED")
else:
    print("RESULT: LOSS DID NOT DECREASE")

if torch.isfinite(final_output["logits"]).all():
    print("Numerical stability: PASSED")
else:
    print("Numerical stability: FAILED")

print("=" * 65)
