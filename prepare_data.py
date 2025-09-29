import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

def create_dataset_csv(transcriptions_dir, audio_dir, output_csv_prefix="data"):
    """
    Parses JSON transcription files and creates train/test CSVs.

    Args:
        transcriptions_dir (str): Path to the directory with JSON files.
        audio_dir (str): Path to the directory with corresponding audio files.
        output_csv_prefix (str): Prefix for the output train/test CSV files.
    """
    data = []
    print(f"Processing transcriptions from: {transcriptions_dir}")

    for json_file in os.listdir(transcriptions_dir):
        if not json_file.endswith(".json"):
            continue

        file_id = os.path.splitext(json_file)[0]
        audio_path = os.path.join(audio_dir, f"{file_id}.mp3") # Assuming .mp3, change if needed

        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found for {json_file}, skipping.")
            continue

        with open(os.path.join(transcriptions_dir, json_file), 'r', encoding='utf-8') as f:
            transcription_data = json.load(f)

        # Concatenate all text segments, filtering out 'REDACTED'
        full_text = " ".join(segment['text'] for segment in transcription_data if segment['text'] != 'REDACTED')
        data.append({"audio": audio_path, "transcription": full_text.strip()})

    df = pd.DataFrame(data)
    train_df, test_df = train_test_split(df, test_size=0.1, random_state=42)

    train_df.to_csv(f"{output_csv_prefix}_train.csv", index=False, encoding='utf-8')
    test_df.to_csv(f"{output_csv_prefix}_test.csv", index=False, encoding='utf-8')
    print(f"Successfully created {output_csv_prefix}_train.csv and {output_csv_prefix}_test.csv")

if __name__ == '__main__':
    # NOTE: Adjust these paths to match your directory structure
    TRANSCRIPTIONS_PATH = 'downloads/transcriptions'
    AUDIO_PATH = 'downloads/audio' # You need to create this folder and place audio files
    create_dataset_csv(TRANSCRIPTIONS_PATH, AUDIO_PATH, output_csv_prefix="whisper_data")