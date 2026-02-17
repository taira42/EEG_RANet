import torch
import torch.nn as nn
import torch.nn.functional as F


class RegionalAttention(nn.Module):
    """Regional Attention mechanism for EEG signal processing"""
    
    def __init__(self, in_channels, num_regions=4):
        super(RegionalAttention, self).__init__()
        self.num_regions = num_regions
        self.in_channels = in_channels
        
        # Attention weights for each region
        self.attention = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(),
            nn.Linear(in_channels // 2, num_regions),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch, channels, regions, time)
        Returns:
            Attended features
        """
        batch, channels, regions, time = x.shape
        
        # Global average pooling over time dimension
        x_pooled = torch.mean(x, dim=-1)  # (batch, channels, regions)
        
        # Compute attention weights
        x_flat = x_pooled.view(batch, -1)  # (batch, channels * regions)
        att_weights = self.attention(x_flat)  # (batch, num_regions)
        
        # Apply attention
        att_weights = att_weights.unsqueeze(1).unsqueeze(-1)  # (batch, 1, num_regions, 1)
        x_attended = x * att_weights
        
        return x_attended, att_weights.squeeze()


class TemporalConvBlock(nn.Module):
    """Temporal Convolutional Block for EEG feature extraction"""
    
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1, padding=3):
        super(TemporalConvBlock, self).__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels, 
                              kernel_size=(1, kernel_size),
                              stride=(1, stride),
                              padding=(0, padding))
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class SpatialConvBlock(nn.Module):
    """Spatial Convolutional Block for EEG channel processing"""
    
    def __init__(self, in_channels, out_channels, num_electrodes):
        super(SpatialConvBlock, self).__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=(num_electrodes, 1),
                              stride=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class RANet(nn.Module):
    """
    Regional Attention Network (RANet) for EEG-based Inner Speech Classification
    
    Architecture:
    1. Temporal feature extraction
    2. Spatial feature extraction
    3. Regional attention mechanism
    4. Classification head
    """
    
    def __init__(self, num_classes=5, num_channels=64, num_regions=4, 
                 temporal_filters=32, spatial_filters=64, dropout=0.5):
        super(RANet, self).__init__()
        
        self.num_classes = num_classes
        self.num_channels = num_channels
        self.num_regions = num_regions
        
        # Temporal feature extraction
        self.temporal_block1 = TemporalConvBlock(1, temporal_filters, kernel_size=7, padding=3)
        self.temporal_block2 = TemporalConvBlock(temporal_filters, temporal_filters * 2, 
                                                  kernel_size=5, padding=2)
        
        # Spatial feature extraction
        self.spatial_block = SpatialConvBlock(temporal_filters * 2, spatial_filters, 
                                               num_channels // num_regions)
        
        # Regional attention
        self.regional_attention = RegionalAttention(spatial_filters * num_regions, num_regions)
        
        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(spatial_filters * num_regions, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        """
        Args:
            x: Input EEG tensor of shape (batch, 1, channels, time_steps)
        Returns:
            logits: Classification logits
            attention_weights: Regional attention weights
        """
        batch_size = x.size(0)
        
        # Temporal feature extraction
        x = self.temporal_block1(x)
        x = self.temporal_block2(x)
        
        # Reshape for regional processing
        # Split channels into regions
        regions = []
        channels_per_region = self.num_channels // self.num_regions
        
        for i in range(self.num_regions):
            start_ch = i * channels_per_region
            end_ch = (i + 1) * channels_per_region
            region_x = x[:, :, start_ch:end_ch, :]
            
            # Spatial feature extraction for each region
            region_features = self.spatial_block(region_x)
            regions.append(region_features)
        
        # Stack regional features
        x = torch.stack(regions, dim=2)  # (batch, filters, regions, 1, time)
        x = x.squeeze(3)  # (batch, filters, regions, time)
        
        # Apply regional attention
        x, att_weights = self.regional_attention(x)
        
        # Global pooling
        x = x.view(batch_size, -1, x.size(-1))  # Flatten spatial dimensions
        x = x.unsqueeze(2)  # Add dimension for pooling
        x = self.avgpool(x)
        x = x.view(batch_size, -1)
        
        # Classification
        logits = self.fc(x)
        
        return logits, att_weights
    
    def get_attention_weights(self, x):
        """Helper method to extract attention weights during inference"""
        with torch.no_grad():
            _, att_weights = self.forward(x)
        return att_weights
