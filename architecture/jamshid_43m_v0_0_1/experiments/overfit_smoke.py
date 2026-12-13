
import random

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

VOCAB_SIZE = 64
BATCH_SIZE = 32
SEQUENCE_LENGTH = 24

TRAINING_STEPS = 500
LEARNING_RATE = 0.003

LOG_INTERVAL = 25

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. Generate synthetic dataset
# ============================================================

def create_dataset():
    """
    Generate deterministic sequences.

    Each sequence follows:

        next_token = (current_token + 7) % VOCAB_SIZE

    Different sequences start with different tokens.
    """

    sequences = []

    for offset in range(BATCH_SIZE):
        sequence = [
            (offset + position * 7) % VOCAB_SIZE
            for position in range(SEQUENCE_LENGTH)
        ]

        sequences.append(sequence)

    return torch.tensor(
        sequences,
        dtype=torch.long,
    )


# ============================================================
# 4. Model configuration
# ============================================================

config = JamshidConfig(
    vocab_size=VOCAB_SIZE,
    hidden_size=64,
    num_layers=2,
    num_heads=4,
    intermediate_size=128,
    max_position_embeddings=SEQUENCE_LENGTH,
    attention_dropout=0.0,
    tie_word_embeddings=True,
)

model = JamshidModel(config).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0,
)


# ============================================================
# 5. Prepare data
# ============================================================

input_ids = create_dataset().to(DEVICE)

# For next-token prediction, model.py performs
# the one-token shift internally.
labels = input_ids.clone()


# ============================================================
# 6. Initial evaluation
# ============================================================

model.eval()

with torch.no_grad():
    initial_output = model(
        input_ids,
        labels=labels,
    )

    initial_loss = initial_output["loss"].item()


# ============================================================
# 7. Training
# ============================================================

print("=" * 60)
print("JAMSHID OVERFITTING SMOKE TEST")
print("=" * 60)

print("Device:", DEVICE)
print("Parameters:", model.get_num_parameters())
print("Dataset shape:", tuple(input_ids.shape))
print("Training steps:", TRAINING_STEPS)
print("Learning rate:", LEARNING_RATE)

print("-" * 60)

print(f"Initial loss: {initial_loss:.6f}")

print("-" * 60)

model.train()

loss_history = []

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

    # Gradient clipping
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
        print(
            f"Step {step:04d}/{TRAINING_STEPS} | "
            f"Loss: {loss_value:.6f} | "
            f"Grad Norm: {grad_norm.item():.4f}"
        )


# ============================================================
# 8. Final evaluation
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
# 9. Results
# ============================================================

print("=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print(f"Initial loss : {initial_loss:.6f}")
print(f"Final loss   : {final_loss:.6f}")
print(f"Accuracy     : {accuracy * 100:.2f}%")

if initial_loss > 0:
    reduction = (
        1.0 - final_loss / initial_loss
    ) * 100

    print(f"Loss reduction: {reduction:.2f}%")

print("-" * 60)

if final_loss < initial_loss * 0.1 and accuracy > 0.95:
    print("RESULT: SUCCESS")
    print("The model successfully learned the synthetic dataset.")

else:
    print("RESULT: NOT PASSED")
    print("The model did not reach the expected thresholds.")

print("=" * 60)
