"""
Example script demonstrating EEG_RANet usage
"""

import torch
import numpy as np
from models import RANet


def example_forward_pass():
    """Demonstrate a forward pass through the RANet model"""
    print("=" * 60)
    print("EEG_RANet Forward Pass Example")
    print("=" * 60)
    
    # Model parameters
    num_classes = 5
    num_channels = 64
    num_regions = 4
    batch_size = 8
    time_steps = 1000
    
    # Create model
    model = RANet(
        num_classes=num_classes,
        num_channels=num_channels,
        num_regions=num_regions,
        temporal_filters=32,
        spatial_filters=64,
        dropout=0.5
    )
    
    print(f"\nModel created with:")
    print(f"  - Number of classes: {num_classes}")
    print(f"  - Number of channels: {num_channels}")
    print(f"  - Number of regions: {num_regions}")
    print(f"  - Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create sample input
    # Shape: (batch_size, 1, channels, time_steps)
    sample_input = torch.randn(batch_size, 1, num_channels, time_steps)
    
    print(f"\nInput shape: {sample_input.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        logits, attention_weights = model(sample_input)
    
    print(f"\nOutput logits shape: {logits.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    
    # Get predictions
    predictions = torch.argmax(logits, dim=1)
    print(f"\nPredictions: {predictions}")
    
    # Show attention weights for first sample
    print(f"\nAttention weights for first sample:")
    for i, weight in enumerate(attention_weights[0]):
        print(f"  Region {i}: {weight:.4f}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


def example_preprocessing():
    """Demonstrate EEG preprocessing"""
    print("\n" + "=" * 60)
    print("EEG Preprocessing Example")
    print("=" * 60)
    
    from utils import preprocess_eeg, normalize_eeg, butter_bandpass_filter
    
    # Create synthetic EEG data
    num_channels = 64
    time_steps = 2500  # 10 seconds at 250 Hz
    
    # Generate sample EEG signal
    t = np.linspace(0, 10, time_steps)
    eeg_data = np.zeros((num_channels, time_steps))
    
    for ch in range(num_channels):
        # Add alpha wave (10 Hz)
        eeg_data[ch] += np.sin(2 * np.pi * 10 * t)
        # Add beta wave (20 Hz)
        eeg_data[ch] += 0.5 * np.sin(2 * np.pi * 20 * t)
        # Add noise
        eeg_data[ch] += np.random.randn(time_steps) * 0.1
    
    print(f"\nRaw EEG shape: {eeg_data.shape}")
    print(f"Raw EEG mean: {np.mean(eeg_data):.4f}")
    print(f"Raw EEG std: {np.std(eeg_data):.4f}")
    
    # Apply preprocessing
    preprocessed = preprocess_eeg(
        eeg_data,
        fs=250,
        lowcut=0.5,
        highcut=50.0,
        normalize_method='zscore'
    )
    
    print(f"\nPreprocessed EEG shape: {preprocessed.shape}")
    print(f"Preprocessed EEG mean: {np.mean(preprocessed):.4f}")
    print(f"Preprocessed EEG std: {np.std(preprocessed):.4f}")
    
    print("\n" + "=" * 60)
    print("Preprocessing example completed!")
    print("=" * 60)


def example_dataset():
    """Demonstrate dataset creation"""
    print("\n" + "=" * 60)
    print("EEG Dataset Example")
    print("=" * 60)
    
    from utils import EEGDataset, EEGAugmentation
    from torch.utils.data import DataLoader
    
    # Create synthetic data
    num_samples = 100
    num_channels = 64
    time_steps = 1000
    num_classes = 5
    
    X = np.random.randn(num_samples, num_channels, time_steps)
    y = np.random.randint(0, num_classes, num_samples)
    
    print(f"\nCreating dataset with {num_samples} samples")
    
    # Create dataset
    dataset = EEGDataset(X, y)
    
    # Create augmentation
    augmentation = EEGAugmentation(
        noise_factor=0.01,
        scale_factor=0.1,
        shift_max=10
    )
    
    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # Get a batch
    batch_data, batch_labels = next(iter(dataloader))
    
    print(f"Batch data shape: {batch_data.shape}")
    print(f"Batch labels shape: {batch_labels.shape}")
    
    # Apply augmentation to one sample
    sample = batch_data[0:1]
    augmented = augmentation(sample)
    
    print(f"\nOriginal sample shape: {sample.shape}")
    print(f"Augmented sample shape: {augmented.shape}")
    
    print("\n" + "=" * 60)
    print("Dataset example completed!")
    print("=" * 60)


if __name__ == '__main__':
    # Run all examples
    example_forward_pass()
    example_preprocessing()
    example_dataset()
    
    print("\n" + "=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)
