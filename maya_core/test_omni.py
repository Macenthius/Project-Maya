import sys
import traceback
from src.config import settings

def main():
    try:
        sys.path.insert(0, settings.model.checkpoint_dir)
        import inference
        from inference import OmniInference
        print("OmniInference imported successfully!")
    except Exception as e:
        print(f"Exception during load: {e}")
        traceback.print_exc()

if __name__ == '__main__':
    main()
