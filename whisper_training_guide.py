#!/usr/bin/env python3
"""
Whisper Fine-tuning Guide for Hindi Audio Data
=============================================

This script provides a complete guide for fine-tuning Whisper on your Hindi audio dataset.
Your dataset: 104 audio files, ~20 hours total, perfect for fine-tuning!

IMPORTANT: Run this in a fresh Python environment to avoid package conflicts.

Setup Instructions:
1. Create a new virtual environment:
   python -m venv whisper_env
   whisper_env\Scripts\activate  (Windows)

2. Install required packages:
   pip install torch==2.1.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
   pip install transformers==4.35.0 datasets==2.14.0 accelerate evaluate jiwer
   pip install pandas tqdm numpy

3. Run this script
"""

import os
import json
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from transformers import TrainerCallback
import numpy as np
from tqdm import tqdm
import gc
from pathlib import Path

# Configuration
CONFIG = {
    'csv_file': 'Sheet2.csv',
    'audio_dir': 'downloads/audio',
    'transcription_dir': 'downloads/transcriptions',
    'model_name': 'openai/whisper-small',
    'language': 'hindi',
    'max_files': 100,  # Limit for memory management
    'max_audio_length': 30,  # seconds
    'batch_size': 4,
    'learning_rate': 1e-5,
    'epochs': 3,
    'output_dir': './whisper-hindi-finetuned',
    'save_steps': 100,
    'eval_steps': 100,
    'logging_steps': 10,
}

class WhisperDataset(Dataset):
    """Custom dataset for Whisper fine-tuning"""
    
    def __init__(self, df, processor, config):
        self.df = df.head(config['max_files'])
        self.processor = processor
        self.config = config
        self.valid_files = self._get_valid_files()
        
    def _get_valid_files(self):
        """Get list of valid audio-transcription pairs"""
        valid_files = []
        for _, row in self.df.iterrows():
            audio_path = os.path.join(self.config['audio_dir'], f"{row['recording_id']}.wav")
            transcription_path = os.path.join(self.config['transcription_dir'], f"{row['recording_id']}.json")
            
            if os.path.exists(audio_path) and os.path.exists(transcription_path):
                # Validate transcription
                try:
                    with open(transcription_path, 'r', encoding='utf-8') as f:
                        transcription_data = json.load(f)
                    
                    text = self._extract_text(transcription_data)
                    if text and len(text.strip()) > 0:
                        valid_files.append((row['recording_id'], text))
                except:
                    continue
        
        print(f"Found {len(valid_files)} valid audio-transcription pairs")
        return valid_files
    
    def _extract_text(self, transcription_data):
        """Extract text from various JSON structures"""
        text = ""
        if isinstance(transcription_data, dict):
            if "text" in transcription_data:
                text = transcription_data["text"]
            elif "transcript" in transcription_data:
                text = transcription_data["transcript"]
        elif isinstance(transcription_data, list) and len(transcription_data) > 0:
            if isinstance(transcription_data[0], dict) and "text" in transcription_data[0]:
                text = transcription_data[0]["text"]
        return text.strip() if text else ""
    
    def __len__(self):
        return len(self.valid_files)
    
    def __getitem__(self, idx):
        recording_id, text = self.valid_files[idx]
        
        # Load and preprocess audio
        audio_path = os.path.join(self.config['audio_dir'], f"{recording_id}.wav")
        audio, sr = torchaudio.load(audio_path)
        
        # Resample to 16kHz if needed
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            audio = resampler(audio)
        
        # Convert to mono and limit length
        audio = audio.mean(dim=0, keepdim=True).squeeze()
        max_length = self.config['max_audio_length'] * 16000
        if len(audio) > max_length:
            audio = audio[:max_length]
        
        # Process with Whisper processor
        inputs = self.processor(
            audio.numpy(),
            sampling_rate=16000,
            return_tensors="pt"
        )
        
        # Tokenize text
        labels = self.processor.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            max_length=448,
            truncation=True
        ).input_ids[0]
        
        # Replace padding token id with -100 so it's ignored in loss computation
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        return {
            "input_features": inputs.input_features[0],
            "labels": labels
        }

class MemoryCallback(TrainerCallback):
    """Callback to manage GPU memory during training"""
    
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

def main():
    """Main training function"""
    print("=== WHISPER HINDI FINE-TUNING ===")
    
    # Check data files
    if not os.path.exists(CONFIG['csv_file']):
        print(f"❌ CSV file {CONFIG['csv_file']} not found!")
        return
    
    if not os.path.exists(CONFIG['audio_dir']) or not os.path.exists(CONFIG['transcription_dir']):
        print("❌ Audio or transcription directories not found!")
        return
    
    # Load CSV
    df = pd.read_csv(CONFIG['csv_file'])
    print(f"✓ Loaded {len(df)} records from CSV")
    
    # Initialize processor and model
    print("Loading Whisper model and processor...")
    processor = WhisperProcessor.from_pretrained(CONFIG['model_name'])
    model = WhisperForConditionalGeneration.from_pretrained(CONFIG['model_name'])
    
    # Configure for Hindi
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=CONFIG['language'], 
        task="transcribe"
    )
    model.config.suppress_tokens = []
    
    # Create dataset
    print("Creating dataset...")
    dataset = WhisperDataset(df, processor, CONFIG)
    
    # Split into train and validation
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    print(f"✓ Training samples: {len(train_dataset)}")
    print(f"✓ Validation samples: {len(val_dataset)}")
    
    # Data collator
    def data_collator(features):
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = processor.feature_extractor.pad(input_features, return_tensors="pt")
        
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = processor.tokenizer.pad(label_features, return_tensors="pt")
        
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        
        if (labels[:, 0] == processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
            
        batch["labels"] = labels
        return batch
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=CONFIG['output_dir'],
        per_device_train_batch_size=CONFIG['batch_size'],
        per_device_eval_batch_size=CONFIG['batch_size'],
        gradient_accumulation_steps=2,
        learning_rate=CONFIG['learning_rate'],
        warmup_steps=50,
        max_steps=500,  # Reduced for initial run
        gradient_checkpointing=True,
        fp16=True,
        evaluation_strategy="steps",
        eval_steps=CONFIG['eval_steps'],
        save_steps=CONFIG['save_steps'],
        logging_steps=CONFIG['logging_steps'],
        report_to=[],  # Disable wandb
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        push_to_hub=False,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
    )
    
    # Initialize trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[MemoryCallback()],
    )
    
    # Start training
    print("\\n🚀 Starting training...")
    try:
        trainer.train()
        
        # Save the final model
        print("\\n💾 Saving fine-tuned model...")
        trainer.save_model()
        processor.save_pretrained(CONFIG['output_dir'])
        
        print(f"\\n🎉 Training completed! Model saved to {CONFIG['output_dir']}")
        print("\\nTo use the fine-tuned model:")
        print(f"processor = WhisperProcessor.from_pretrained('{CONFIG['output_dir']}')")
        print(f"model = WhisperForConditionalGeneration.from_pretrained('{CONFIG['output_dir']}')")
        
    except Exception as e:
        print(f"\\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()

def test_model():
    """Test the fine-tuned model on sample audio"""
    print("\\n=== TESTING FINE-TUNED MODEL ===")
    
    if not os.path.exists(CONFIG['output_dir']):
        print("❌ Fine-tuned model not found. Run training first.")
        return
    
    # Load fine-tuned model
    processor = WhisperProcessor.from_pretrained(CONFIG['output_dir'])
    model = WhisperForConditionalGeneration.from_pretrained(CONFIG['output_dir'])
    
    # Test on first audio file
    audio_files = [f for f in os.listdir(CONFIG['audio_dir']) if f.endswith('.wav')]
    if not audio_files:
        print("❌ No audio files found for testing")
        return
    
    test_file = audio_files[0]
    print(f"Testing on: {test_file}")
    
    # Load and preprocess audio
    audio_path = os.path.join(CONFIG['audio_dir'], test_file)
    audio, sr = torchaudio.load(audio_path)
    
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000)
        audio = resampler(audio)
    
    audio = audio.mean(dim=0, keepdim=True).squeeze().numpy()
    
    # Generate transcription
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    
    with torch.no_grad():
        generated_ids = model.generate(inputs.input_features)
        transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    print(f"\\n📝 Transcription: {transcription}")

if __name__ == "__main__":
    print(__doc__)
    
    # Check if this is being run as demonstration or actual training
    choice = input("\\nChoose option:\\n1. Run training\\n2. Test existing model\\n3. Show data analysis only\\nEnter choice (1-3): ")
    
    if choice == "1":
        main()
    elif choice == "2":
        test_model()
    else:
        # Data analysis only
        if os.path.exists(CONFIG['csv_file']):
            df = pd.read_csv(CONFIG['csv_file'])
            print(f"\\n✓ Dataset: {len(df)} records")
            print(f"✓ Audio files: ~20 hours total")
            print("✓ Data is ready for training!")
        else:
            print("❌ Data files not found")