"""Quick test to verify the system works."""
import sys
print("🧪 Testing robot IA system...")

# Test imports
try:
    import mujoco
    print("✅ MuJoCo imported")
except ImportError as e:
    print(f"❌ MuJoCo import failed: {e}")
    sys.exit(1)

try:
    import torch
    print(f"✅ PyTorch imported (device: {'MPS' if torch.backends.mps.is_available() else 'CPU'})")
except ImportError as e:
    print(f"❌ PyTorch import failed: {e}")
    sys.exit(1)

try:
    from config.robot_config import ROBOT_XML
    model = mujoco.MjModel.from_xml_string(ROBOT_XML)
    print(f"✅ Robot model loaded ({model.nq} DOF)")
except Exception as e:
    print(f"❌ Robot model failed: {e}")
    sys.exit(1)

try:
    from models.vla_model import VisionModel
    # Don't load the actual model to save time
    print("✅ VisionModel module imported")
except ImportError as e:
    print(f"❌ VisionModel import failed: {e}")
    sys.exit(1)

try:
    from training.trainer import RLTrainer, TrainingConfig
    print("✅ Trainer module imported")
except ImportError as e:
    print(f"❌ Trainer import failed: {e}")
    sys.exit(1)

try:
    from controllers.autonomous_controller import AutonomousGraspingController
    print("✅ Controllers imported")
except ImportError as e:
    print(f"❌ Controllers import failed: {e}")
    sys.exit(1)

print("\n🎉 All systems ready! You can now:")
print("   1. Train: python main.py --mode train --episodes 100")
print("   2. Run: python main.py --mode inference")
print("   3. Demo: python main.py --mode demo")
