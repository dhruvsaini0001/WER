import torch
import torchaudio
import evaluate
from datasets import load_dataset, Audio
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)

# It's good practice to run installations in your terminal/shell before running the script.
# If you are in a Jupyter/Colab notebook, you can uncomment the following line.
# Make sure to restart the kernel after installation.
# !pip install --upgrade transformers datasets torchaudio soundfile librosa sentencepiece evaluate

# -----------------------------
# 1. Load Whisper processor (feature extractor and tokenizer)
# -----------------------------
MODEL_NAME = "openai/whisper-small"
LANGUAGE = "Hindi"
TASK = "transcribe"

feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
tokenizer = WhisperTokenizer.from_pretrained(MODEL_NAME, language=LANGUAGE, task=TASK)
processor = WhisperProcessor.from_pretrained(MODEL_NAME, language=LANGUAGE, task=TASK)

# -----------------------------
# 2. Load your dataset
# -----------------------------
# Example: assuming your data is in CSV: columns: ["audio", "transcription"]
# The `audio` column should contain paths to your audio files.
# The `load_dataset` function with `Audio` casting will handle loading and resampling.

dataset = load_dataset("Sheet2.csv", data_files={"train": "whisper_data_train.csv", "test": "whisper_data_test.csv"})

# Whisper expects audio at 16kHz. The Audio feature handles resampling automatically.
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

# -----------------------------
# 3. Preprocess data
# -----------------------------
def prepare_dataset(batch):
    # load and resample audio data from 48 to 16kHz
    audio = batch["audio"]

    # compute log-Mel input features from input audio array
    # The feature extractor expects a list of arrays, so we wrap `audio["array"]`
    batch["input_features"] = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    # encode target text to label ids
    # Ensure the transcription is a string
    transcription = batch.get("transcription", "")
    transcription = "" if transcription is None else transcription
    batch["labels"] = processor.tokenizer(transcription).input_ids
    return batch

print("Preprocessing dataset...")
dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names["train"], num_proc=1) # Use num_proc > 1 for faster processing
print("Preprocessing finished.")

# -----------------------------
# 4. Define Data Collator, Model, and Metrics
# -----------------------------
data_collator = DataCollatorForSeq2Seq(
    processor=processor,
    model=None, # The model is not needed for the data collator for Whisper
    padding=True
)

wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    # Replace -100 (the default ignore index) with the pad_token_id
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    # Decode predictions and labels
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    # Compute WER
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)

# Set the forced decoder ids for generation
model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language=LANGUAGE, task=TASK)

# -----------------------------
# 5. Training Arguments
# -----------------------------
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-hindi-finetuned",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,  # effective batch size = 8 * 2 = 16
    learning_rate=1e-5,
    lr_scheduler_type="linear",
    warmup_steps=500,
    num_train_epochs=3,
    evaluation_strategy="steps",
    eval_steps=500,
    save_steps=500,
    logging_steps=100,
    predict_with_generate=True,
    fp16=torch.cuda.is_available(),  # Use fp16 only if a GPU is available
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
)

# -----------------------------
# 6. Trainer
# -----------------------------
trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    tokenizer=processor.feature_extractor, # Pass the feature_extractor to correctly pad inputs
)

# -----------------------------
# 7. Train and Evaluate
# -----------------------------
print("Starting training...")
trainer.train()
print("Training finished.")

print("Evaluating model...")
results = trainer.evaluate()
print(f"Final WER: {results['eval_wer']:.4f}")