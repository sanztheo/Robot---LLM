"""
Checkpoint management for saving and loading trained models.

This module handles model persistence, allowing training to be resumed
and best models to be preserved across sessions.
"""

import os
import torch
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any


class CheckpointManager:
    """Manages model checkpoints and training state persistence."""

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.models_dir = self.checkpoint_dir / "models"
        self.models_dir.mkdir(exist_ok=True)

        self.best_dir = self.checkpoint_dir / "best"
        self.best_dir.mkdir(exist_ok=True)

        self.logs_dir = self.checkpoint_dir / "logs"
        self.logs_dir.mkdir(exist_ok=True)

        # Metadata file
        self.metadata_file = self.checkpoint_dir / "training_metadata.json"
        self.metadata = self._load_metadata()

    def _load_metadata(self) -> Dict:
        """Load training metadata."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {
            'total_episodes': 0,
            'best_success_rate': 0.0,
            'training_sessions': [],
            'created_at': datetime.now().isoformat()
        }

    def _save_metadata(self):
        """Save training metadata."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)

    def save_checkpoint(self, checkpoint: Dict, episode: int,
                       is_best: bool = False) -> str:
        """
        Save training checkpoint.

        Args:
            checkpoint: Dictionary containing model state and training info
            episode: Current episode number
            is_best: Whether this is the best model so far

        Returns:
            Path to saved checkpoint
        """
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"checkpoint_ep{episode}_{timestamp}.pth"
        filepath = self.models_dir / filename

        # Add metadata to checkpoint
        checkpoint['timestamp'] = timestamp
        checkpoint['episode'] = episode

        # Save checkpoint
        torch.save(checkpoint, filepath)

        # Save as best model if specified
        if is_best:
            best_path = self.best_dir / "best_model.pth"
            shutil.copy(filepath, best_path)

            # Update best model info
            best_info = {
                'episode': episode,
                'success_rate': checkpoint.get('best_success_rate', 0.0),
                'timestamp': timestamp,
                'original_file': str(filename)
            }
            with open(self.best_dir / "best_info.json", 'w') as f:
                json.dump(best_info, f, indent=2)

        # Update metadata
        self.metadata['total_episodes'] = checkpoint.get('total_episodes', episode)
        self.metadata['last_checkpoint'] = str(filename)
        self.metadata['last_saved'] = timestamp

        if is_best:
            self.metadata['best_success_rate'] = checkpoint.get('best_success_rate', 0.0)
            self.metadata['best_episode'] = episode

        # Add to training sessions log
        session_info = {
            'episode': episode,
            'timestamp': timestamp,
            'success_rate': checkpoint.get('best_success_rate', 0.0),
            'epsilon': checkpoint.get('epsilon', 0.0),
            'file': str(filename)
        }
        self.metadata['training_sessions'].append(session_info)

        self._save_metadata()

        # Clean old checkpoints (keep last 10)
        self._cleanup_old_checkpoints()

        return str(filepath)

    def load_checkpoint(self, checkpoint_path: Optional[str] = None) -> Optional[Dict]:
        """
        Load checkpoint from file.

        Args:
            checkpoint_path: Path to checkpoint file. If None, loads best model.

        Returns:
            Checkpoint dictionary or None if not found
        """
        if checkpoint_path is None:
            # Load best model by default
            checkpoint_path = self.best_dir / "best_model.pth"
        else:
            checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            print(f"⚠️ Checkpoint not found: {checkpoint_path}")
            return None

        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            print(f"✅ Loaded checkpoint from: {checkpoint_path}")
            return checkpoint
        except Exception as e:
            print(f"❌ Error loading checkpoint: {e}")
            return None

    def load_latest(self) -> Optional[Dict]:
        """
        Load the most recent checkpoint.

        Returns:
            Latest checkpoint or None
        """
        # Get all checkpoint files
        checkpoints = list(self.models_dir.glob("checkpoint_*.pth"))

        if not checkpoints:
            print("⚠️ No checkpoints found")
            return None

        # Sort by modification time
        latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
        return self.load_checkpoint(str(latest))

    def load_best(self) -> Optional[Dict]:
        """
        Load the best model checkpoint.

        Returns:
            Best checkpoint or None
        """
        best_path = self.best_dir / "best_model.pth"
        if best_path.exists():
            return self.load_checkpoint(str(best_path))
        else:
            print("⚠️ No best model found")
            return None

    def list_checkpoints(self) -> list:
        """
        List all available checkpoints.

        Returns:
            List of checkpoint information
        """
        checkpoints = []

        # List regular checkpoints
        for checkpoint_file in sorted(self.models_dir.glob("checkpoint_*.pth")):
            info = {
                'file': checkpoint_file.name,
                'path': str(checkpoint_file),
                'size': checkpoint_file.stat().st_size / 1024 / 1024,  # MB
                'modified': datetime.fromtimestamp(checkpoint_file.stat().st_mtime).isoformat()
            }
            checkpoints.append(info)

        # Add best model if exists
        best_path = self.best_dir / "best_model.pth"
        if best_path.exists():
            best_info_file = self.best_dir / "best_info.json"
            if best_info_file.exists():
                with open(best_info_file, 'r') as f:
                    best_info = json.load(f)
            else:
                best_info = {}

            checkpoints.append({
                'file': 'best_model.pth',
                'path': str(best_path),
                'size': best_path.stat().st_size / 1024 / 1024,
                'modified': datetime.fromtimestamp(best_path.stat().st_mtime).isoformat(),
                'episode': best_info.get('episode', 'unknown'),
                'success_rate': best_info.get('success_rate', 0.0),
                'is_best': True
            })

        return checkpoints

    def _cleanup_old_checkpoints(self, keep_last: int = 10):
        """
        Remove old checkpoints, keeping only the most recent ones.

        Args:
            keep_last: Number of recent checkpoints to keep
        """
        checkpoints = sorted(
            self.models_dir.glob("checkpoint_*.pth"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        if len(checkpoints) > keep_last:
            for checkpoint in checkpoints[keep_last:]:
                checkpoint.unlink()
                print(f"  🗑️ Removed old checkpoint: {checkpoint.name}")

    def save_training_log(self, episode: int, metrics: Dict):
        """
        Save training metrics to log file.

        Args:
            episode: Current episode
            metrics: Dictionary of metrics to log
        """
        log_file = self.logs_dir / f"training_log_{datetime.now().strftime('%Y%m%d')}.jsonl"

        log_entry = {
            'episode': episode,
            'timestamp': datetime.now().isoformat(),
            **metrics
        }

        with open(log_file, 'a') as f:
            json.dump(log_entry, f)
            f.write('\n')

    def get_training_summary(self) -> Dict:
        """
        Get summary of training progress.

        Returns:
            Dictionary with training statistics
        """
        summary = {
            'total_episodes': self.metadata.get('total_episodes', 0),
            'best_success_rate': self.metadata.get('best_success_rate', 0.0),
            'best_episode': self.metadata.get('best_episode', 0),
            'num_checkpoints': len(list(self.models_dir.glob("checkpoint_*.pth"))),
            'last_saved': self.metadata.get('last_saved', 'Never'),
            'training_sessions': len(self.metadata.get('training_sessions', []))
        }

        # Add best model info if exists
        best_info_file = self.best_dir / "best_info.json"
        if best_info_file.exists():
            with open(best_info_file, 'r') as f:
                best_info = json.load(f)
                summary['best_model'] = best_info

        return summary


class ModelExporter:
    """Export trained models for deployment."""

    @staticmethod
    def export_onnx(model: torch.nn.Module, save_path: str,
                     input_shapes: Dict[str, tuple]):
        """
        Export model to ONNX format for deployment.

        Args:
            model: PyTorch model to export
            save_path: Path to save ONNX model
            input_shapes: Dictionary of input names and shapes
        """
        model.eval()

        # Create dummy inputs
        dummy_vision = torch.randn(1, 768)
        dummy_sensor = torch.randn(1, 16)

        # Export to ONNX
        torch.onnx.export(
            model,
            (dummy_vision, dummy_sensor),
            save_path,
            input_names=['vision_features', 'sensor_data'],
            output_names=['q_values'],
            dynamic_axes={
                'vision_features': {0: 'batch_size'},
                'sensor_data': {0: 'batch_size'},
                'q_values': {0: 'batch_size'}
            },
            opset_version=11
        )
        print(f"✅ Model exported to ONNX: {save_path}")

    @staticmethod
    def export_torchscript(model: torch.nn.Module, save_path: str):
        """
        Export model to TorchScript for optimized inference.

        Args:
            model: PyTorch model to export
            save_path: Path to save TorchScript model
        """
        model.eval()

        # Create example inputs
        example_vision = torch.randn(1, 768)
        example_sensor = torch.randn(1, 16)

        # Trace the model
        traced_model = torch.jit.trace(model, (example_vision, example_sensor))

        # Save traced model
        traced_model.save(save_path)
        print(f"✅ Model exported to TorchScript: {save_path}")