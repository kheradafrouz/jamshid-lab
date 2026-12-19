
import torch
import torch.nn.functional as F

from torch.nn.attention import (
    SDPBackend,
    sdpa_kernel,
)

# Jamshid 12M configuration
BATCH_SIZE = 24
N_HEADS = 8
SEQ_LEN = 512
HEAD_DIM = 32

DEVICE = "cuda"
DTYPE = torch.float16

assert torch.cuda.is_available()

print("=" * 60)
print("JAMSHID - FLASH ATTENTION COMPATIBILITY TEST")
print("=" * 60)

print("GPU:", torch.cuda.get_device_name())
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

print(
    "Flash available:",
    torch.backends.cuda.is_flash_attention_available()
)

# Exact attention tensor dimensions.
q = torch.randn(
    BATCH_SIZE,
    N_HEADS,
    SEQ_LEN,
    HEAD_DIM,
    device=DEVICE,
    dtype=DTYPE,
    requires_grad=True,
)

k = torch.randn_like(q, requires_grad=True)
v = torch.randn_like(q, requires_grad=True)

print("\nTensor configuration:")
print("Shape:", tuple(q.shape))
print("Dtype:", q.dtype)

# Test forced Flash Attention.
print("\nTesting forced Flash Attention...")

try:

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.1,
            is_causal=True,
        )

        loss = output.float().square().mean()
        loss.backward()

    torch.cuda.synchronize()

    print("FLASH ATTENTION: SUCCESS")
    print("Output shape:", tuple(output.shape))
    print("Output finite:", torch.isfinite(output).all().item())
    print("Gradient finite:", torch.isfinite(q.grad).all().item())

except Exception as error:

    print("FLASH ATTENTION: FAILED")
    print(type(error).__name__, error)

print("\nTesting automatic SDPA...")

q.grad = None
k.grad = None
v.grad = None

try:

    output = F.scaled_dot_product_attention(
        q,
        k,
        v,
        dropout_p=0.1,
        is_causal=True,
    )

    loss = output.float().square().mean()
    loss.backward()

    torch.cuda.synchronize()

    print("AUTOMATIC SDPA: SUCCESS")
    print("Output shape:", tuple(output.shape))

except Exception as error:

    print("AUTOMATIC SDPA: FAILED")
    print(type(error).__name__, error)

print("\n" + "=" * 60)
print("TEST COMPLETED")
print("=" * 60)
