
import random
import time

import torch
import torch.nn as nn

from jamshid_43m_v0_0_1.config import JamshidConfig
from jamshid_43m_v0_0_1.model import JamshidModel


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 4
SEQUENCE_LENGTH = 32

TRAINING_STEPS = 300
LEARNING_RATE = 3e-4
LOG_INTERVAL = 25

SYNTHETIC_VOCAB_SIZE = 64
STEP_SIZE = 7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if DEVICE.type != "cuda":
    raise RuntimeError("This experiment requires CUDA.")


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# ============================================================
# DATA GENERATION
# ============================================================

def generate_sequences(start_values):
    sequences = []

    for start in start_values:
        sequence = [
            (start + position * STEP_SIZE) % SYNTHETIC_VOCAB_SIZE
            for position in range(SEQUENCE_LENGTH)
        ]

        sequences.append(sequence)

    return torch.tensor(
        sequences,
        dtype=torch.long,
        device=DEVICE,
    )


# Training and validation use different starting values.
train_starts = list(range(0, 32))
validation_starts = list(range(32, 40))

train_data = generate_sequences(train_starts)
validation_data = generate_sequences(validation_starts)

assert train_data.shape == (32, SEQUENCE_LENGTH)
assert validation_data.shape == (8, SEQUENCE_LENGTH)

assert set(train_starts).isdisjoint(set(validation_starts))


# ============================================================
# MODEL
# ============================================================

config = JamshidConfig()

assert config.parameter_count == 42_904_512

model = JamshidModel(config).to(DEVICE)

actual_parameters = model.get_num_parameters()

assert actual_parameters == config.parameter_count


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0,
)


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(dataset):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for start in range(0, len(dataset), BATCH_SIZE):
        batch = dataset[start:start + BATCH_SIZE]

        output = model(batch, labels=batch)

        predictions = output["logits"][:, :-1, :].argmax(dim=-1)
        targets = batch[:, 1:]

        total_loss += output["loss"].item() * targets.numel()
        total_correct += (predictions == targets).sum().item()
        total_tokens += targets.numel()

    average_loss = total_loss / total_tokens
    accuracy = total_correct / total_tokens

    return average_loss, accuracy


# ============================================================
# INITIAL EVALUATION
# ============================================================

torch.cuda.synchronize()

torch.cuda.reset_peak_memory_stats(DEVICE)

initial_allocated = torch.cuda.memory_allocated(DEVICE)

initial_train_loss, initial_train_accuracy = evaluate(train_data)
initial_val_loss, initial_val_accuracy = evaluate(validation_data)


# ============================================================
# TRAINING
# ============================================================

print("=" * 70)
print("JAMSHID 43M - GENERALIZATION SMOKE TEST")
print("=" * 70)

print("Device:", torch.cuda.get_device_name(DEVICE))
print("Precision: FP32")
print("Parameters:", actual_parameters)

print("Training dataset:", tuple(train_data.shape))
print("Validation dataset:", tuple(validation_data.shape))

print("Training steps:", TRAINING_STEPS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)

print("-" * 70)

print(f"Initial Train Loss: {initial_train_loss:.6f}")
print(f"Initial Val Loss:   {initial_val_loss:.6f}")

print("-" * 70)

start_time = time.perf_counter()

for step in range(1, TRAINING_STEPS + 1):

    model.train()

    # Randomly select training sequences.
    indices = torch.randperm(
        len(train_data),
        device=DEVICE,
    )[:BATCH_SIZE]

    batch = train_data[indices]

    optimizer.zero_grad(set_to_none=True)

    output = model(batch, labels=batch)

    loss = output["loss"]

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss at step {step}")

    loss.backward()

    grad_norm = nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    if not torch.isfinite(grad_norm):
        raise RuntimeError(f"Non-finite gradient at step {step}")

    optimizer.step()

    if step == 1 or step % LOG_INTERVAL == 0:

        torch.cuda.synchronize()

        train_loss, train_accuracy = evaluate(train_data)
        val_loss, val_accuracy = evaluate(validation_data)

        print(
            f"Step {step:03d}/{TRAINING_STEPS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Acc: {val_accuracy * 100:.2f}% | "
            f"Grad Norm: {grad_norm.item():.4f}"
        )


# ============================================================
# FINAL EVALUATION
# ============================================================

torch.cuda.synchronize()

training_time = time.perf_counter() - start_time

final_train_loss, final_train_accuracy = evaluate(train_data)
final_val_loss, final_val_accuracy = evaluate(validation_data)

peak_allocated = torch.cuda.max_memory_allocated(DEVICE)
peak_reserved = torch.cuda.max_memory_reserved(DEVICE)

initial_mb = initial_allocated / (1024 ** 2)
peak_allocated_mb = peak_allocated / (1024 ** 2)
peak_reserved_mb = peak_reserved / (1024 ** 2)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(f"Initial Train Loss : {initial_train_loss:.6f}")
print(f"Final Train Loss   : {final_train_loss:.6f}")

print(f"Initial Val Loss   : {initial_val_loss:.6f}")
print(f"Final Val Loss     : {final_val_loss:.6f}")

print("-" * 70)

print(f"Train Accuracy     : {final_train_accuracy * 100:.2f}%")
print(f"Validation Accuracy: {final_val_accuracy * 100:.2f}%")

print("-" * 70)

generalization_gap = final_val_loss - final_train_loss

print(f"Generalization Gap : {generalization_gap:.6f}")

print("-" * 70)

print(f"Training Time      : {training_time:.2f} seconds")
print(f"Average Step Time  : {training_time / TRAINING_STEPS:.4f} seconds")

print("-" * 70)

print(f"Initial VRAM       : {initial_mb:.2f} MB")
print(f"Peak Allocated VRAM: {peak_allocated_mb:.2f} MB")
print(f"Peak Reserved VRAM : {peak_reserved_mb:.2f} MB")

print("-" * 70)

if final_train_loss < initial_train_loss:
    print("Training Loss: DECREASED")
else:
    print("Training Loss: DID NOT DECREASE")

if final_val_loss < initial_val_loss:
    print("Validation Loss: DECREASED")
else:
    print("Validation Loss: DID NOT DECREASE")

if final_val_loss > final_train_loss:
    print("Generalization Gap: POSITIVE")
else:
    print("Generalization Gap: ZERO OR NEGATIVE")

print("=" * 70)
