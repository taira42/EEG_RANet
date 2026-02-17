import numpy as np
import torch
from torch.utils.data import Dataset


class EEGDataset(Dataset):
    """Dataset class for EEG data"""
    
    def __init__(self, data, labels, transform=None):
        """
        Args:
            data: EEG data array of shape (samples, channels, time_steps)
            labels: Labels array of shape (samples,)
            transform: Optional transform to be applied on a sample
        """
        self.data = data
        self.labels = labels
        self.transform = transform
        
        # Convert to torch tensors
        if not isinstance(self.data, torch.Tensor):
            self.data = torch.FloatTensor(self.data)
        if not isinstance(self.labels, torch.Tensor):
            self.labels = torch.LongTensor(self.labels)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        
        # Add channel dimension if needed
        if len(sample.shape) == 2:
            sample = sample.unsqueeze(0)  # (1, channels, time_steps)
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample, label


class EEGAugmentation:
    """Data augmentation techniques for EEG signals"""
    
    def __init__(self, noise_factor=0.01, scale_factor=0.1, shift_max=10):
        self.noise_factor = noise_factor
        self.scale_factor = scale_factor
        self.shift_max = shift_max
    
    def add_noise(self, signal):
        """Add Gaussian noise to signal"""
        noise = torch.randn_like(signal) * self.noise_factor
        return signal + noise
    
    def scale(self, signal):
        """Random scaling of signal amplitude"""
        scale = 1.0 + (torch.rand(1) - 0.5) * 2 * self.scale_factor
        return signal * scale
    
    def time_shift(self, signal):
        """Random time shift of signal (circular shift)"""
        shift = torch.randint(-self.shift_max, self.shift_max + 1, (1,)).item()
        if shift == 0:
            return signal
        elif shift > 0:
            # Shift right: move elements to the right, wrap end to beginning
            signal = torch.cat([signal[:, :, -shift:], signal[:, :, :-shift]], dim=2)
        else:  # shift < 0
            # Shift left: move elements to the left, wrap beginning to end
            shift = -shift  # Make positive for indexing
            signal = torch.cat([signal[:, :, shift:], signal[:, :, :shift]], dim=2)
        return signal
    
    def __call__(self, signal):
        """Apply random augmentation"""
        if torch.rand(1) > 0.5:
            signal = self.add_noise(signal)
        if torch.rand(1) > 0.5:
            signal = self.scale(signal)
        if torch.rand(1) > 0.5:
            signal = self.time_shift(signal)
        return signal
