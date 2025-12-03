"""
Setup Script for Patient Simulator
Installs required dependencies
"""

import subprocess
import sys

def install_package(package, extra_args=None):
    """Install a package using pip"""
    try:
        cmd = [sys.executable, "-m", "pip", "install", package]
        if extra_args:
            cmd.extend(extra_args)
        
        print(f"Installing {package}...")
        subprocess.check_call(cmd)
        print(f"✅ {package} installed successfully\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install {package}: {e}\n")
        return False

def main():
    print("="*60)
    print("PATIENT SIMULATOR - DEPENDENCY INSTALLATION")
    print("="*60 + "\n")
    
    packages = [
        ("huggingface_hub", None),
        ("chromadb", None),
        ("sentence-transformers", None),
        ("pandas", None),
        ("numpy", None),
    ]
    
    # Install basic packages
    for package, args in packages:
        install_package(package, args)
    
    # Removed llama-cpp-python installation as we now use Hugging Face API
    
    # Optional: Whisper
    print("\n" + "="*60)
    print("Optional: Install OpenAI Whisper for speech-to-text?")
    print("="*60)
    choice = input("Install Whisper? (y/N): ").strip().lower()
    
    if choice == 'y':
        install_package("openai-whisper")
        install_package("pyaudio")
    
    print("\n" + "="*60)
    print("✅ INSTALLATION COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Download Llama model (see QUICKSTART_SETUP.md)")
    print("2. Run: python rag_system.py (to setup RAG database)")
    print("3. Run: python main_simulator.py <path_to_model.gguf>")
    print("\n")

if __name__ == "__main__":
    main()
