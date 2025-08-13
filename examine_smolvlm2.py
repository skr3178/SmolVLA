#!/usr/bin/env python3
"""
Script to examine the SmolVLM2-500M-Video-Instruct model structure
"""

import os
import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from pathlib import Path

def check_cache_status():
    """Check if the model is already cached and show cache info"""
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    model_cache = cache_dir / "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
    
    print("=== Cache Status ===")
    if model_cache.exists():
        print(f"✅ Model is cached at: {model_cache}")
        
        # Check snapshot directory
        snapshots_dir = model_cache / "snapshots"
        if snapshots_dir.exists():
            snapshots = list(snapshots_dir.iterdir())
            if snapshots:
                snapshot = snapshots[0]  # Get the first snapshot
                print(f"📁 Snapshot: {snapshot.name}")
                
                # Check for model files
                model_file = snapshot / "model.safetensors"
                if model_file.exists():
                    print(f"📦 Model file: {model_file.name}")
                    # Get file size
                    try:
                        size_bytes = model_file.stat().st_size
                        size_gb = size_bytes / (1024**3)
                        print(f"💾 Model size: {size_gb:.2f} GB ({size_bytes:,} bytes)")
                    except:
                        print("💾 Model size: Unable to determine")
                else:
                    print("❌ Model file not found in snapshot")
    else:
        print("❌ Model is NOT cached")
        print(f"Cache directory: {cache_dir}")
    
    print()

def examine_model_config():
    """Load and examine the model configuration"""
    print("=== Model Configuration ===")
    try:
        config = AutoConfig.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        print(f"Model type: {config.model_type}")
        print(f"Architecture: {config.architectures}")
        print(f"Hidden size: {config.hidden_size}")
        print(f"Number of layers: {config.num_hidden_layers}")
        print(f"Number of attention heads: {config.num_attention_heads}")
        print(f"Intermediate size: {config.intermediate_size}")
        print(f"Max position embeddings: {config.max_position_embeddings}")
        print(f"Vocabulary size: {config.vocab_size}")
        
        # Check for vision-specific config
        if hasattr(config, 'vision_config'):
            print(f"\n=== Vision Config ===")
            vision_config = config.vision_config
            print(f"Image size: {vision_config.image_size}")
            print(f"Patch size: {vision_config.patch_size}")
            print(f"Num channels: {vision_config.num_channels}")
            print(f"Hidden size: {vision_config.hidden_size}")
            print(f"Num layers: {vision_config.num_hidden_layers}")
        
        # Check for text-specific config
        if hasattr(config, 'text_config'):
            print(f"\n=== Text Config ===")
            text_config = config.text_config
            print(f"Hidden size: {text_config.hidden_size}")
            print(f"Num layers: {text_config.num_hidden_layers}")
            print(f"Num attention heads: {text_config.num_attention_heads}")
            print(f"Intermediate size: {text_config.intermediate_size}")
        
    except Exception as e:
        print(f"❌ Error loading config: {e}")
    
    print()

def examine_model_structure():
    """Load and examine the actual model structure"""
    print("=== Model Structure ===")
    try:
        print("Loading model (this may take a moment)...")
        model = AutoModelForImageTextToText.from_pretrained(
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            device_map="cpu",
            torch_dtype="float32",
            low_cpu_mem_usage=True,
        )
        
        print("✅ Model loaded successfully!")
        print(f"Model class: {type(model).__name__}")
        
        # Examine the main components
        print(f"\n=== Main Model Components ===")
        print(f"Model: {type(model.model).__name__}")
        
        # Check for vision model
        if hasattr(model.model, 'vision_model'):
            print(f"Vision model: {type(model.model.vision_model).__name__}")
            print(f"  - Number of layers: {len(model.model.vision_model.layers)}")
            print(f"  - Hidden size: {model.model.vision_model.config.hidden_size}")
        
        # Check for text model
        if hasattr(model.model, 'text_model'):
            print(f"Text model: {type(model.model.text_model).__name__}")
            print(f"  - Number of layers: {len(model.model.text_model.layers)}")
            print(f"  - Hidden size: {model.model.text_model.config.hidden_size}")
        
        # Check for connector
        if hasattr(model.model, 'connector'):
            print(f"Connector: {type(model.model.connector).__name__}")
        
        # Check for language model head
        if hasattr(model, 'lm_head'):
            print(f"Language model head: {type(model.lm_head).__name__}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"\n=== Parameter Count ===")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Frozen parameters: {total_params - trainable_params:,}")
        
        # Memory usage
        if torch.cuda.is_available():
            print(f"\n=== GPU Memory Usage ===")
            print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            print(f"GPU memory cached: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        import traceback
        traceback.print_exc()
    
    print()

def examine_processor():
    """Examine the model processor"""
    print("=== Model Processor ===")
    try:
        processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        print(f"Processor class: {type(processor).__name__}")
        
        if hasattr(processor, 'tokenizer'):
            print(f"Tokenizer: {type(processor.tokenizer).__name__}")
            print(f"  - Vocabulary size: {processor.tokenizer.vocab_size}")
            print(f"  - Model max length: {processor.tokenizer.model_max_length}")
        
        if hasattr(processor, 'image_processor'):
            print(f"Image processor: {type(processor.image_processor).__name__}")
            print(f"  - Image size: {processor.image_processor.size}")
            print(f"  - Mean: {processor.image_processor.image_mean}")
            print(f"  - Std: {processor.image_processor.image_std}")
        
    except Exception as e:
        print(f"❌ Error loading processor: {e}")
    
    print()

def main():
    """Main function to run all examinations"""
    print("🔍 SmolVLM2-500M-Video-Instruct Model Examination")
    print("=" * 60)
    
    # Check cache status
    check_cache_status()
    
    # Examine configuration
    examine_model_config()
    
    # Examine processor
    examine_processor()
    
    # Examine model structure (this will load the model)
    examine_model_structure()
    
    print("✅ Examination complete!")

if __name__ == "__main__":
    main()
