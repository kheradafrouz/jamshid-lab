
import time
import torch

from jamshid import GPT2Config, GPT2Model


def main():
    assert torch.cuda.is_available(), "CUDA is not available"

    device = torch.device("cuda")
    config = GPT2Config()

    print("Initializing Jamshid...")
    model = GPT2Model(config).to(device)
    model = torch.compile(model, mode="default")
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=0.01,
    )

    batch_size = 2
    seq_length = 128

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(batch_size, seq_length),
        device=device,
    )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Parameters:", model.num_parameters())
    print("Batch size:", batch_size)
    print("Sequence length:", seq_length)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)

    outputs = model(
        input_ids=input_ids,
        labels=input_ids,
    )

    loss = outputs["loss"]
    assert torch.isfinite(loss), f"Invalid loss: {loss.item()}"

    loss.backward()

    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), (
                f"Non-finite gradient in {name}"
            )

    optimizer.step()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print("\n--- CUDA Training Smoke Test ---")
    print("Loss:", loss.item())
    print("Peak GPU memory:", round(peak_memory, 3), "GB")
    print("Step time:", round(elapsed, 3), "seconds")
    print("CUDA test: PASS")


if __name__ == "__main__":
    main()
