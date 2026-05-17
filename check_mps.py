#!/usr/bin/env python3
"""
Verify MPS (Metal Performance Shaders) setup for Apple Silicon training.
Run this before training to confirm GPU acceleration is available.
"""

import sys
import torch

def check_mps():
    print("=" * 50)
    print("🍎 MPS (Apple Silicon GPU) Setup Check")
    print("=" * 50)

    # 1. PyTorch version
    print(f"\n📦 PyTorch version: {torch.__version__}")

    # 2. MPS availability
    mps_available = torch.backends.mps.is_available()
    mps_built = torch.backends.mps.is_built()

    print(f"   MPS built:     {mps_built}")
    print(f"   MPS available: {mps_available}")

    if not mps_built:
        print("\n❌ PyTorch was NOT built with MPS support.")
        print("   Install the correct PyTorch build:")
        print("   pip install torch torchvision torchaudio")
        return False

    if not mps_available:
        print("\n❌ MPS is built but NOT available on this machine.")
        print("   Requires macOS 12.3+ and Apple Silicon (M1/M2/M3/M4).")
        return False

    # 3. Quick MPS tensor test
    print("\n🧪 Running MPS tensor test...")
    try:
        device = torch.device("mps")
        x = torch.randn(3, 3, device=device)
        y = torch.randn(3, 3, device=device)
        z = x @ y  # Matrix multiply on MPS
        print(f"   ✅ MPS tensor operation successful!")
        print(f"   Result shape: {z.shape}, device: {z.device}")
    except Exception as e:
        print(f"   ❌ MPS tensor test failed: {e}")
        return False

    # 4. Memory info
    print(f"\n💾 MPS Memory:")
    try:
        allocated = torch.mps.current_allocated_memory() / 1e6
        print(f"   Current allocated: {allocated:.1f} MB")
    except AttributeError:
        print("   (Memory tracking not available in this PyTorch version)")

    # 5. CUDA check (should be False on Mac)
    print(f"\n   CUDA available: {torch.cuda.is_available()} (expected: False on Mac)")

    # 6. Recommended training settings
    print(f"\n{'=' * 50}")
    print("✅ MPS IS READY FOR TRAINING")
    print(f"{'=' * 50}")
    print("""
Recommended settings for MPS training:
  • accelerator = "mps"
  • precision   = 32        (FP16 not fully supported on MPS)
  • num_workers = 0         (multiprocessing issues with MPS)
  • pin_memory  = False     (not supported with MPS)
  • batch_size  = 2         (start small, increase if memory allows)

Usage:
  python setup_dataset.py   # Download & prepare dataset
  python model_download.py  # Download pre-trained model
  python train.py           # Train with MPS acceleration
""")
    return True


if __name__ == "__main__":
    success = check_mps()
    sys.exit(0 if success else 1)
