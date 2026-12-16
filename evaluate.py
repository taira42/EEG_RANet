import os
import yaml
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from models import RANet
from utils import EEGDataset
from torch.utils.data import DataLoader


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model(checkpoint_path, config, device):
    """Load trained model from checkpoint"""
    model = RANet(
        num_classes=config['model']['num_classes'],
        num_channels=config['model']['num_channels'],
        num_regions=config['model']['num_regions'],
        temporal_filters=config['model']['temporal_filters'],
        spatial_filters=config['model']['spatial_filters'],
        dropout=config['model']['dropout']
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model


def predict(model, dataloader, device):
    """Make predictions on dataset"""
    all_predictions = []
    all_labels = []
    all_attention_weights = []
    
    with torch.no_grad():
        for data, labels in dataloader:
            data = data.to(device)
            
            outputs, att_weights = model(data)
            _, predicted = torch.max(outputs.data, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_attention_weights.extend(att_weights.cpu().numpy())
    
    return np.array(all_predictions), np.array(all_labels), np.array(all_attention_weights)


def plot_confusion_matrix(y_true, y_pred, classes, save_path=None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_attention_weights(attention_weights, num_samples=5, save_path=None):
    """Plot regional attention weights"""
    num_regions = attention_weights.shape[1]
    
    fig, axes = plt.subplots(num_samples, 1, figsize=(10, 2 * num_samples))
    
    for i in range(min(num_samples, len(attention_weights))):
        if num_samples == 1:
            ax = axes
        else:
            ax = axes[i]
        
        ax.bar(range(num_regions), attention_weights[i])
        ax.set_xlabel('Region')
        ax.set_ylabel('Attention Weight')
        ax.set_title(f'Sample {i + 1}')
        ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Attention weights plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Evaluate EEG RANet model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to test data (.npz file)')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Directory to save results')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load configuration
    config = load_config(args.config)
    
    # Set device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = load_model(args.checkpoint, config, device)
    
    # Load data
    print("Loading data...")
    data_file = np.load(args.data)
    X = data_file['data']  # (samples, channels, time_steps)
    y = data_file['labels']  # (samples,)
    
    print(f"Data shape: {X.shape}, Labels shape: {y.shape}")
    
    # Create dataset and dataloader
    dataset = EEGDataset(X, y)
    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4
    )
    
    # Make predictions
    print("Making predictions...")
    predictions, labels, attention_weights = predict(model, dataloader, device)
    
    # Calculate metrics
    accuracy = 100. * np.mean(predictions == labels)
    print(f"\nAccuracy: {accuracy:.2f}%")
    
    # Print classification report
    class_names = [f'Class {i}' for i in range(config['model']['num_classes'])]
    print("\nClassification Report:")
    print(classification_report(labels, predictions, target_names=class_names))
    
    # Plot confusion matrix
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(labels, predictions, class_names, save_path=cm_path)
    
    # Plot attention weights
    att_path = os.path.join(args.output_dir, 'attention_weights.png')
    plot_attention_weights(attention_weights, num_samples=10, save_path=att_path)
    
    # Save predictions
    results_path = os.path.join(args.output_dir, 'predictions.npz')
    np.savez(results_path,
             predictions=predictions,
             labels=labels,
             attention_weights=attention_weights)
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
