import numpy as np
from scipy import signal


def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    """
    Apply Butterworth bandpass filter to EEG data
    
    Args:
        data: EEG data (channels, time_steps)
        lowcut: Lower frequency bound (Hz)
        highcut: Upper frequency bound (Hz)
        fs: Sampling frequency (Hz)
        order: Filter order
    
    Returns:
        Filtered EEG data
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = signal.butter(order, [low, high], btype='band')
    
    filtered_data = np.zeros_like(data)
    for ch in range(data.shape[0]):
        filtered_data[ch] = signal.filtfilt(b, a, data[ch])
    
    return filtered_data


def normalize_eeg(data, method='zscore'):
    """
    Normalize EEG data
    
    Args:
        data: EEG data (channels, time_steps)
        method: Normalization method ('zscore', 'minmax', 'robust')
    
    Returns:
        Normalized EEG data
    """
    if method == 'zscore':
        mean = np.mean(data, axis=1, keepdims=True)
        std = np.std(data, axis=1, keepdims=True)
        std = np.where(std == 0, 1, std)  # Avoid division by zero
        normalized = (data - mean) / std
        
    elif method == 'minmax':
        min_val = np.min(data, axis=1, keepdims=True)
        max_val = np.max(data, axis=1, keepdims=True)
        range_val = max_val - min_val
        range_val = np.where(range_val == 0, 1, range_val)
        normalized = (data - min_val) / range_val
        
    elif method == 'robust':
        median = np.median(data, axis=1, keepdims=True)
        q75 = np.percentile(data, 75, axis=1, keepdims=True)
        q25 = np.percentile(data, 25, axis=1, keepdims=True)
        iqr = q75 - q25
        iqr = np.where(iqr == 0, 1, iqr)
        normalized = (data - median) / iqr
        
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized


def preprocess_eeg(data, fs=250, lowcut=0.5, highcut=50.0, normalize_method='zscore'):
    """
    Complete preprocessing pipeline for EEG data
    
    Args:
        data: Raw EEG data (channels, time_steps)
        fs: Sampling frequency (Hz)
        lowcut: Lower frequency bound for bandpass filter (Hz)
        highcut: Upper frequency bound for bandpass filter (Hz)
        normalize_method: Normalization method
    
    Returns:
        Preprocessed EEG data
    """
    # Apply bandpass filter
    filtered_data = butter_bandpass_filter(data, lowcut, highcut, fs)
    
    # Normalize
    normalized_data = normalize_eeg(filtered_data, method=normalize_method)
    
    return normalized_data


def segment_eeg(data, window_size, overlap=0.5):
    """
    Segment EEG data into overlapping windows
    
    Args:
        data: EEG data (channels, time_steps)
        window_size: Size of each window in samples
        overlap: Overlap ratio (0-1)
    
    Returns:
        List of segmented EEG windows
    """
    channels, time_steps = data.shape
    step = int(window_size * (1 - overlap))
    
    segments = []
    start = 0
    while start + window_size <= time_steps:
        segment = data[:, start:start + window_size]
        segments.append(segment)
        start += step
    
    return np.array(segments)


def compute_psd(data, fs=250, nperseg=256):
    """
    Compute Power Spectral Density for EEG data
    
    Args:
        data: EEG data (channels, time_steps)
        fs: Sampling frequency (Hz)
        nperseg: Length of each segment for PSD computation
    
    Returns:
        frequencies: Frequency bins
        psd: Power spectral density (channels, frequencies)
    """
    channels, time_steps = data.shape
    
    psds = []
    for ch in range(channels):
        freqs, psd = signal.welch(data[ch], fs=fs, nperseg=nperseg)
        psds.append(psd)
    
    return freqs, np.array(psds)
