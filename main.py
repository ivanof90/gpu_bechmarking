import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models


def get_model(name: str, num_classes: int = 1000):
    name = name.lower()
    if name == "resnet18":
        model = models.resnet18(weights=None, num_classes=num_classes)
    elif name == "resnet50":
        model = models.resnet50(weights=None, num_classes=num_classes)
    elif name == "resnext101":
        model = models.resnext101_32x8d(weights=None, num_classes=num_classes)
    elif name == "wide_resnet101":
        model = models.wide_resnet101_2(weights=None, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Simple GPU training benchmark")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device, e.g. cuda:0 or cuda:1")
    parser.add_argument("--model", type=str, default="resnet18",
                        help="Model name: resnet18 | resnet50 | vit_b_16")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Batch size")
    parser.add_argument("--num-steps", type=int, default=200,
                        help="Total number of training steps (including warmup)")
    parser.add_argument("--warmup-steps", type=int, default=50,
                        help="Number of warmup steps (not timed)")
    parser.add_argument("--mixed-precision", action="store_true",
                        help="Use autocast (FP16/BF16) if available")
    parser.add_argument("--image-size", type=int, default=224,
                        help="Input image size (square)")
    parser.add_argument("--num-classes", type=int, default=1000,
                        help="Number of classes")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This benchmark is for GPUs.")

    device = torch.device(args.device)
    torch.cuda.set_device(device)

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    # Optional small speed optimizations
    torch.backends.cudnn.benchmark = True

    # Model, loss, optimizer
    model = get_model(args.model, num_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # Synthetic data (same shape as ImageNet-like images)
    inputs = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)
    targets = torch.randint(0, args.num_classes, (args.batch_size,), device=device)

    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision)

    # Warmup + benchmark
    total_time = 0.0
    total_steps_measured = 0
    total_samples_measured = 0

    print(f"Running benchmark on {device} with model={args.model}, "
          f"batch_size={args.batch_size}, steps={args.num_steps}, "
          f"warmup={args.warmup_steps}, mixed_precision={args.mixed_precision}")

    # Clear GPU memory stats
    torch.cuda.reset_peak_memory_stats(device)

    for step in range(args.num_steps):
        torch.cuda.synchronize(device)
        start = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        if args.mixed_precision:
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        torch.cuda.synchronize(device)
        end = time.perf_counter()
        step_time = end - start

        if step >= args.warmup_steps:
            total_time += step_time
            total_steps_measured += 1
            total_samples_measured += args.batch_size

        if (step + 1) % 50 == 0 or step == args.num_steps - 1:
            print(f"Step {step + 1}/{args.num_steps} - loss={loss.item():.4f}")

    avg_step_time = total_time / max(total_steps_measured, 1)
    throughput = total_samples_measured / max(total_time, 1e-9)

    max_mem_bytes = torch.cuda.max_memory_allocated(device)
    max_mem_gb = max_mem_bytes / (1024**3)

    props = torch.cuda.get_device_properties(device)

    print("\n=== GPU BENCHMARK RESULTS ===")
    print(f"GPU: {props.name}")
    print(f"Device: {device}")
    print(f"Compute capability: {props.major}.{props.minor}")
    print(f"Batch size: {args.batch_size}")
    print(f"Model: {args.model}")
    print(f"Mixed precision: {args.mixed_precision}")
    print(f"Measured steps: {total_steps_measured}")
    print(f"Average step time: {avg_step_time:.6f} s/step")
    print(f"Throughput: {throughput:.2f} samples/second")
    print(f"Max memory allocated: {max_mem_gb:.2f} GB")


if __name__ == "__main__":
    main()