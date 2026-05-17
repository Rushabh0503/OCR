#!/usr/bin/env python3
"""
Convert PyTorch Lightning checkpoint to HuggingFace format.
"""
import os
import torch
from train import DonutModelModule, DonutProcessor

def main():
    print("=" * 60)
    print("🔄 Converting PyTorch Lightning Checkpoint to HuggingFace")
    print("=" * 60)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(current_dir, "donut_trained_model", "donut-best-checkpoint.ckpt")
    hf_save_dir = os.path.join(current_dir, "model")
    
    if not os.path.exists(ckpt_path):
        print(f"❌ Checkpoint not found at: {ckpt_path}")
        return

    print("📦 Loading Donut processor...")
    processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base")
    
    print(f"🧠 Loading weights from: {ckpt_path}")
    print("   (This might take a moment depending on your Mac's memory...)")
    
    # Load the PyTorch Lightning module from the checkpoint
    try:
        model_module = DonutModelModule.load_from_checkpoint(ckpt_path, processor=processor, map_location=torch.device('cpu'))
    except Exception as e:
        print(f"❌ Failed to load checkpoint: {e}")
        return
        
    print("\n💾 Saving HuggingFace weights...")
    os.makedirs(hf_save_dir, exist_ok=True)
    model_module.model.save_pretrained(hf_save_dir)
    processor.save_pretrained(hf_save_dir)
    
    print(f"\n✅ Successfully exported model to: {hf_save_dir}")
    print("   You can now run `python3 app.py` to test the UI!")

if __name__ == "__main__":
    main()
