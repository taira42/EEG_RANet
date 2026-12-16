import numpy as np
import argparse
from utils import preprocess_eeg, segment_eeg


def prepare_data(raw_data, raw_labels, config):
    """
    Prepare raw EEG data for training
    
    Args:
        raw_data: List or array of raw EEG trials (each trial: channels x time_steps)
        raw_labels: List or array of labels for each trial
        config: Dictionary with preprocessing parameters
    
    Returns:
        X: Preprocessed and segmented data
        y: Corresponding labels
    """
    processed_data = []
    processed_labels = []
    
    fs = config.get('sampling_rate', 250)
    lowcut = config.get('lowcut', 0.5)
    highcut = config.get('highcut', 50.0)
    normalize_method = config.get('normalize_method', 'zscore')
    window_size = config.get('window_size', 1000)
    overlap = config.get('overlap', 0.5)
    
    print(f"Processing {len(raw_data)} trials...")
    
    for i, (trial, label) in enumerate(zip(raw_data, raw_labels)):
        # Preprocess
        preprocessed = preprocess_eeg(
            trial, 
            fs=fs, 
            lowcut=lowcut, 
            highcut=highcut,
            normalize_method=normalize_method
        )
        
        # Segment if trial is longer than window size
        if preprocessed.shape[1] > window_size:
            segments = segment_eeg(preprocessed, window_size, overlap)
            for segment in segments:
                processed_data.append(segment)
                processed_labels.append(label)
        else:
            # Pad if necessary
            if preprocessed.shape[1] < window_size:
                pad_width = window_size - preprocessed.shape[1]
                preprocessed = np.pad(preprocessed, ((0, 0), (0, pad_width)), mode='edge')
            processed_data.append(preprocessed)
            processed_labels.append(label)
        
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(raw_data)} trials")
    
    X = np.array(processed_data)
    y = np.array(processed_labels)
    
    print(f"Final data shape: {X.shape}")
    print(f"Final labels shape: {y.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    
    return X, y


def create_synthetic_data(num_samples=1000, num_channels=64, time_steps=1000, num_classes=5):
    """
    Create synthetic EEG data for testing
    
    Args:
        num_samples: Number of samples to generate
        num_channels: Number of EEG channels
        time_steps: Number of time steps per trial
        num_classes: Number of classes
    
    Returns:
        X: Synthetic EEG data
        y: Synthetic labels
    """
    print(f"Generating {num_samples} synthetic EEG samples...")
    
    X = []
    y = []
    
    for i in range(num_samples):
        # Generate random EEG-like signals
        # Add multiple frequency components to simulate EEG
        t = np.linspace(0, time_steps / 250, time_steps)  # Assuming 250 Hz
        
        trial = np.zeros((num_channels, time_steps))
        for ch in range(num_channels):
            # Add multiple frequency components (alpha, beta, gamma waves)
            alpha = np.sin(2 * np.pi * 10 * t + np.random.rand() * 2 * np.pi)  # 10 Hz
            beta = 0.5 * np.sin(2 * np.pi * 20 * t + np.random.rand() * 2 * np.pi)  # 20 Hz
            gamma = 0.3 * np.sin(2 * np.pi * 40 * t + np.random.rand() * 2 * np.pi)  # 40 Hz
            noise = np.random.randn(time_steps) * 0.1
            
            trial[ch] = alpha + beta + gamma + noise
        
        X.append(trial)
        y.append(i % num_classes)
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"Generated data shape: {X.shape}")
    print(f"Generated labels shape: {y.shape}")
    
    return X, y


def main():
    parser = argparse.ArgumentParser(description='Prepare EEG data')
    parser.add_argument('--output', type=str, required=True,
                        help='Output path for processed data (.npz)')
    parser.add_argument('--synthetic', action='store_true',
                        help='Generate synthetic data for testing')
    parser.add_argument('--num_samples', type=int, default=1000,
                        help='Number of synthetic samples (if --synthetic)')
    parser.add_argument('--num_channels', type=int, default=64,
                        help='Number of EEG channels')
    parser.add_argument('--time_steps', type=int, default=1000,
                        help='Number of time steps per trial')
    parser.add_argument('--num_classes', type=int, default=5,
                        help='Number of classes')
    args = parser.parse_args()
    
    if args.synthetic:
        # Generate synthetic data
        X, y = create_synthetic_data(
            num_samples=args.num_samples,
            num_channels=args.num_channels,
            time_steps=args.time_steps,
            num_classes=args.num_classes
        )
    else:
        # Load and prepare real data
        # This is a placeholder - replace with actual data loading
        print("Please implement loading of your specific EEG dataset")
        print("For now, generating synthetic data...")
        X, y = create_synthetic_data(
            num_samples=args.num_samples,
            num_channels=args.num_channels,
            time_steps=args.time_steps,
            num_classes=args.num_classes
        )
    
    # Preprocess data
    config = {
        'sampling_rate': 250,
        'lowcut': 0.5,
        'highcut': 50.0,
        'normalize_method': 'zscore',
        'window_size': args.time_steps,
        'overlap': 0.5
    }
    
    X_processed, y_processed = prepare_data(X, y, config)
    
    # Save processed data
    np.savez(args.output, data=X_processed, labels=y_processed)
    print(f"\nProcessed data saved to {args.output}")


if __name__ == '__main__':
    main()
