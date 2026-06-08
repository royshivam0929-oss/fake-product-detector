"""
Setup and installation helper for Fake Product Detection System.
Handles dependency installation with Python 3.14 compatibility.
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent


def upgrade_pip():
    """Upgrade pip to latest version."""
    print("\n[1/4] Upgrading pip...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
            check=True,
            capture_output=False
        )
        print("✓ pip upgraded successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error upgrading pip: {e}")
        return False


def install_setuptools():
    """Install/upgrade setuptools (needed for building packages)."""
    print("\n[2/4] Installing setuptools...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", "setuptools", "wheel"],
            check=True,
            capture_output=False
        )
        print("✓ setuptools and wheel installed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing setuptools: {e}")
        return False


def install_requirements():
    """Install project requirements."""
    print("\n[3/4] Installing project requirements...")
    requirements_file = PROJECT_ROOT / "requirements.txt"
    
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(requirements_file)],
            check=True,
            capture_output=False
        )
        print("✓ All requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing requirements: {e}")
        print("\nTrying alternative installation method...")
        # Try with no-build-isolation
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-build-isolation", 
                 "-r", str(requirements_file)],
                check=True,
                capture_output=False
            )
            print("✓ Requirements installed with alternative method")
            return True
        except subprocess.CalledProcessError as e2:
            print(f"✗ Alternative installation also failed: {e2}")
            return False


def download_nltk_data():
    """Download required NLTK data."""
    print("\n[4/4] Downloading NLTK data...")
    try:
        import nltk
        nltk.download('vader_lexicon', quiet=True)
        nltk.download('punkt', quiet=True)
        print("✓ NLTK data downloaded")
        return True
    except Exception as e:
        print(f"⚠ Warning: Could not download NLTK data: {e}")
        print("  You can run this manually later with:")
        print('  python -c "import nltk; nltk.download(\'vader_lexicon\'); nltk.download(\'punkt\')"')
        return True


def main():
    """Run setup process."""
    print("\n" + "="*70)
    print("FAKE PRODUCT DETECTION SYSTEM - SETUP")
    print("="*70)
    print(f"\nPython Version: {sys.version}")
    print(f"Project Root: {PROJECT_ROOT}")
    
    # Run setup steps
    if not upgrade_pip():
        print("\n⚠ Warning: pip upgrade failed, continuing anyway...")
    
    if not install_setuptools():
        print("\n⚠ Warning: setuptools installation failed, continuing anyway...")
    
    if not install_requirements():
        print("\n✗ Failed to install requirements")
        print("\nPlease try manually:")
        print(f"  pip install -r {PROJECT_ROOT}/requirements.txt")
        return False
    
    download_nltk_data()
    
    print("\n" + "="*70)
    print("SETUP COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Generate sample data:  python quickstart.py")
    print("  2. Train models:          python train_model.py")
    print("  3. Start web app:         python app/app.py")
    print("\nThen open http://localhost:5000 in your browser")
    print("="*70 + "\n")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
