import os
import torchaudio
from tqdm import tqdm

def calculate_total_audio_duration(audio_folder):
    """
    Calculate the total duration of all audio files in the specified folder.
    
    Args:
        audio_folder (str): Path to the folder containing audio files
    
    Returns:
        tuple: (total_duration_seconds, total_files, file_details)
    """
    if not os.path.exists(audio_folder):
        print(f"Audio folder '{audio_folder}' does not exist!")
        return 0, 0, []
    
    audio_files = [f for f in os.listdir(audio_folder) if f.endswith(('.wav', '.mp3', '.flac', '.m4a'))]
    print(f"Found {len(audio_files)} audio files")
    
    if len(audio_files) == 0:
        print("No audio files found!")
        return 0, 0, []
    
    total_duration = 0
    file_details = []
    successful_files = 0
    failed_files = 0
    
    print("Calculating duration for each file...")
    for filename in tqdm(audio_files[:100]):  # Process first 100 files for quick estimation
        filepath = os.path.join(audio_folder, filename)
        try:
            # Load audio file and get duration
            waveform, sample_rate = torchaudio.load(filepath)
            duration = waveform.shape[1] / sample_rate  # Duration in seconds
            
            total_duration += duration
            file_details.append({
                'filename': filename,
                'duration_seconds': duration,
                'sample_rate': sample_rate
            })
            successful_files += 1
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            failed_files += 1
    
    # If we only processed 100 files, estimate total for all files
    if len(audio_files) > 100:
        avg_duration = total_duration / successful_files if successful_files > 0 else 0
        estimated_total_duration = avg_duration * len(audio_files)
        print(f"\nEstimated total duration based on first 100 files:")
        print(f"Average duration per file: {avg_duration:.2f} seconds ({avg_duration/60:.2f} minutes)")
        print(f"Estimated total for all {len(audio_files)} files: {estimated_total_duration:.2f} seconds")
        print(f"Estimated total: {estimated_total_duration/3600:.2f} hours")
        return estimated_total_duration, len(audio_files), file_details
    else:
        return total_duration, successful_files, file_details

def format_duration(seconds):
    """Convert seconds to hours, minutes, seconds format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

# Main execution
if __name__ == "__main__":
    audio_folder = "downloads/audio"
    
    print("=== Audio Duration Calculator ===")
    print(f"Analyzing audio files in: {audio_folder}")
    print()
    
    total_duration, total_files, file_details = calculate_total_audio_duration(audio_folder)
    
    if total_duration > 0:
        print(f"\n=== RESULTS ===")
        print(f"Total files processed: {total_files}")
        print(f"Total duration: {total_duration:.2f} seconds")
        print(f"Total duration: {total_duration/60:.2f} minutes")
        print(f"Total duration: {total_duration/3600:.2f} hours")
        print(f"Formatted duration: {format_duration(total_duration)}")
        
        if len(file_details) > 0:
            print(f"\nAverage file duration: {total_duration/len(file_details):.2f} seconds")
            
            # Show some statistics
            durations = [f['duration_seconds'] for f in file_details]
            print(f"Shortest file: {min(durations):.2f} seconds")
            print(f"Longest file: {max(durations):.2f} seconds")
            
            # Show first 5 files as examples
            print(f"\nFirst 5 files:")
            for i, details in enumerate(file_details[:5]):
                print(f"  {i+1}. {details['filename']}: {details['duration_seconds']:.2f}s")
    else:
        print("No audio files found or processed successfully.")