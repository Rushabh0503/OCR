#!/usr/bin/env python3
"""
Download the medical-prescription-dataset from Hugging Face.

The dataset already comes pre-split into train/val/test with images + annotations.
We download the entire dataset repo and create split files for the training script.

Dataset: chinmays18/medical-prescription-dataset
Structure:
  train/images/*.png + train/annotations/*.json  (800 samples)
  val/images/*.png   + val/annotations/*.json    (100 samples)
  test/images/*.png  + test/annotations/*.json   (100 samples)
"""

import os
import json
import glob
from pathlib import Path

def main():
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # ─── Step 1: Download dataset repo from HuggingFace ──────────
    print("📥 Downloading dataset from HuggingFace: chinmays18/medical-prescription-dataset")
    print("   This may take a few minutes (~984 MB)...\n")
    
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("❌ 'huggingface_hub' not found. Installing...")
        import subprocess
        subprocess.check_call(["pip3", "install", "huggingface-hub"])
        from huggingface_hub import snapshot_download
    
    # Download the entire dataset repo
    dataset_dir = os.path.join(project_root, "dataset_download")
    snapshot_download(
        repo_id="chinmays18/medical-prescription-dataset",
        repo_type="dataset",
        local_dir=dataset_dir,
        local_dir_use_symlinks=False
    )
    
    print(f"\n✅ Dataset downloaded to: {dataset_dir}\n")

    # ─── Step 2: Move data into project structure ─────────────────
    # The dataset already has train/val/test structure
    import shutil
    
    for split in ["train", "val", "test"]:
        src_images = os.path.join(dataset_dir, split, "images")
        src_annotations = os.path.join(dataset_dir, split, "annotations")
        dst_images = os.path.join(project_root, split, "images")
        dst_annotations = os.path.join(project_root, split, "annotations")
        
        # Create destination dirs
        os.makedirs(dst_images, exist_ok=True)
        os.makedirs(dst_annotations, exist_ok=True)
        
        # Copy image files
        if os.path.exists(src_images):
            for f in os.listdir(src_images):
                src = os.path.join(src_images, f)
                dst = os.path.join(dst_images, f)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
        
        # Copy annotation files
        if os.path.exists(src_annotations):
            for f in os.listdir(src_annotations):
                src = os.path.join(src_annotations, f)
                dst = os.path.join(dst_annotations, f)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
        
        n_images = len(glob.glob(os.path.join(dst_images, "*.png")))
        n_annotations = len(glob.glob(os.path.join(dst_annotations, "*.json")))
        print(f"   {split}: {n_images} images, {n_annotations} annotations")

    # ─── Step 3: Create split files ───────────────────────────────
    print("\n📝 Creating split files...")
    splits_dir = os.path.join(project_root, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    
    for split in ["train", "val", "test"]:
        images_dir = os.path.join(project_root, split, "images")
        filenames = sorted([f for f in os.listdir(images_dir) if f.endswith(".png")])
        
        split_file = os.path.join(splits_dir, f"{split}.txt")
        with open(split_file, "w") as f:
            f.write("\n".join(filenames))
        
        print(f"   {split}.txt: {len(filenames)} entries")

    # ─── Step 4: Verify annotation format ─────────────────────────
    print("\n🔎 Verifying annotation format...")
    sample_ann_path = glob.glob(os.path.join(project_root, "train", "annotations", "*.json"))[0]
    with open(sample_ann_path) as f:
        sample_ann = json.load(f)
    
    print(f"   Sample annotation ({os.path.basename(sample_ann_path)}):")
    print(f"   {json.dumps(sample_ann, indent=2)[:500]}")
    
    # Check if it has the expected 'gt_text' -> 'text_sequence' structure
    if "gt_text" in sample_ann:
        if isinstance(sample_ann["gt_text"], dict) and "text_sequence" in sample_ann["gt_text"]:
            print("\n   ✅ Format matches expected structure: gt_text.text_sequence")
        else:
            print(f"\n   ⚠️  gt_text found but structure differs: {type(sample_ann['gt_text'])}")
    elif "gt_parse" in sample_ann:
        print("\n   ℹ️  Found 'gt_parse' key instead of 'gt_text'. Will need adapter.")
    else:
        print(f"\n   ⚠️  Unexpected keys: {list(sample_ann.keys())}")

    # ─── Step 5: Cleanup download dir (optional) ──────────────────
    print(f"\n🧹 You can remove the download cache with:")
    print(f"   rm -rf {dataset_dir}")

    # ─── Summary ──────────────────────────────────────────────────
    train_count = len(glob.glob(os.path.join(project_root, "train", "images", "*.png")))
    val_count = len(glob.glob(os.path.join(project_root, "val", "images", "*.png")))
    test_count = len(glob.glob(os.path.join(project_root, "test", "images", "*.png")))
    
    print(f"\n{'=' * 60}")
    print("✅ DATASET SETUP COMPLETE")
    print(f"{'=' * 60}")
    print(f"""
Directory structure:
  {project_root}/
  ├── train/
  │   ├── images/      ({train_count} PNG files)
  │   └── annotations/ ({train_count} JSON files)
  ├── val/
  │   ├── images/      ({val_count} PNG files)
  │   └── annotations/ ({val_count} JSON files)
  ├── test/
  │   ├── images/      ({test_count} PNG files)
  │   └── annotations/ ({test_count} JSON files)
  └── splits/
      ├── train.txt
      ├── val.txt
      └── test.txt

Next steps:
  1. Download the pre-trained model:  python3 model_download.py
  2. Run training:                    python3 train.py
  3. Or launch the Gradio app:        python3 app.py
""")


if __name__ == "__main__":
    main()
