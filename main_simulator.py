"""
Main Medical Simulator Pipeline
Integrates Whisper + Llama (Patient + Evaluator) + RAG
"""

import sys
import os
from pathlib import Path

# Import components
from rag_system import MedicalRAGSystem
from llama_controller import LlamaController
from patient_simulator import PatientSimulator
from evaluator import DoctorEvaluator

class MedicalSimulatorPipeline:
    def __init__(self, llama_model_path, use_whisper=False):
        """
        Initialize the complete simulation pipeline
        
        Args:
            llama_model_path: Path to Llama GGUF model
            use_whisper: Whether to use Whisper for speech-to-text
        """
        print("\n" + "="*70)
        print("MEDICAL SIMULATOR PIPELINE - INITIALIZATION")
        print("="*70 + "\n")
        
        # Initialize Whisper if requested
        self.use_whisper = use_whisper
        self.whisper = None
        if use_whisper:
            try:
                from whisper_transcriber import WhisperTranscriber
                print("1. Loading Whisper model...")
                self.whisper = WhisperTranscriber(model_size="base")
                print("✅ Whisper ready\n")
            except ImportError:
                print("⚠️  Whisper not available. Install with: pip install openai-whisper")
                print("   Falling back to text input\n")
                self.use_whisper = False
        
        # Initialize RAG system
        print("2. Setting up RAG system...")
        self.rag = MedicalRAGSystem(csv_path="all_scenarios_CLEAR_RAG.csv")
        
        # Initialize Llama
        print("3. Loading Llama model...")
        # Auto-detect GPU layers
        n_gpu_layers = 0  # Default to CPU
        try:
            import torch
            if torch.cuda.is_available():
                n_gpu_layers = 35  # Use GPU if available
                print(f"   🎮 GPU detected - using {n_gpu_layers} layers on GPU")
        except ImportError:
            print("   💻 Using CPU (slower)")
        
        self.llama = LlamaController(
            model_path=llama_model_path,
            n_gpu_layers=n_gpu_layers
        )
        
        # Initialize patient simulator
        print("4. Initializing patient simulator...")
        self.patient = PatientSimulator(self.llama)
        
        # Initialize evaluator
        print("5. Initializing evaluator...")
        self.evaluator = DoctorEvaluator(self.llama, self.rag)
        
        print("="*70)
        print("✅ PIPELINE READY!")
        print("="*70 + "\n")
    
    def start_simulation(self, scenario_id=None, scenario_index=None):
        """
        Start interactive simulation
        
        Args:
            scenario_id: Specific scenario ID to use
            scenario_index: Scenario index (1-based) to use
        """
        # Select scenario
        if not scenario_id and not scenario_index:
            self.patient.list_scenarios()
            choice = input("\nSelect scenario number (or press Enter for random): ").strip()
            if choice.isdigit():
                scenario_index = int(choice)
        
        scenario = self.patient.select_scenario(
            scenario_id=scenario_id,
            scenario_index=scenario_index
        )
        
        if not scenario:
            print("❌ Failed to select scenario")
            return
        
        # Display scenario info
        print("\n" + "="*70)
        print(f"SCENARIO: {scenario['scenario_name']}")
        print("="*70)
        print(f"Context: {scenario['clinical_context']}")
        print(f"Scenes: {len(scenario['scenes'])}")
        print("="*70 + "\n")
        
        print("Instructions:")
        print("  - Respond to the patient as a doctor would")
        print("  - Type 'quit' to end simulation")
        print("  - Type 'next' to advance to next scene")
        print("  - Type 'score' to see current scene info")
        print("\n" + "="*70 + "\n")
        
        # Get first patient response
        patient_response = self.patient.generate_patient_response()
        print(f"👤 Patient/Family: {patient_response}\n")
        
        # Conversation loop
        turn = 1
        while True:
            print(f"{'─'*70}")
            print(f"Turn {turn}")
            print(f"{'─'*70}\n")
            
            # Get doctor's response
            if self.use_whisper and self.whisper:
                print("🎤 Recording... (speak now, 10 seconds)")
                doctor_response = self.whisper.transcribe_realtime(duration=10)
                print(f"📝 Transcribed: {doctor_response}\n")
            else:
                doctor_response = input("🩺 Doctor: ").strip()
            
            # Handle commands
            if doctor_response.lower() in ['quit', 'exit', 'end']:
                print("\n👋 Simulation ended.")
                self.show_summary()
                break
            
            if doctor_response.lower() == 'next':
                if self.patient.advance_scene():
                    patient_response = self.patient.generate_patient_response()
                    print(f"\n👤 Patient/Family: {patient_response}\n")
                else:
                    print("\n📍 No more scenes in this scenario.")
                continue
            
            if doctor_response.lower() == 'score':
                scene_info = self.patient.get_current_scene_info()
                print(f"\n📍 Current Scene: {scene_info['scene_type']}")
                print(f"   Scene {scene_info['scene_number']}/{scene_info['total_scenes']}")
                print(f"   Role: {scene_info['family_role']}\n")
                continue
            
            if not doctor_response:
                print("⚠️  Please provide a response\n")
                continue
            
            # Evaluate doctor's response
            print("\n⏳ Evaluating your response...\n")
            scenario_context = f"{scenario['scenario_name']}: {scenario['clinical_context']}"
            evaluation = self.evaluator.evaluate_response(doctor_response, scenario_context)
            
            # Display evaluation
            self.evaluator.display_evaluation(evaluation)
            
            # Generate patient's next response
            print("⏳ Patient thinking...\n")
            patient_response = self.patient.generate_patient_response(doctor_response)
            print(f"👤 Patient/Family: {patient_response}\n")
            
            # Auto-advance scene every 3 turns
            if turn % 3 == 0 and turn > 0:
                if self.patient.advance_scene():
                    print("📍 Automatically advanced to next scene\n")
            
            turn += 1
    
    def show_summary(self):
        """Show conversation summary"""
        print("\n" + "="*70)
        print("CONVERSATION SUMMARY")
        print("="*70)
        
        history = self.patient.conversation_history
        print(f"\nTotal turns: {len([h for h in history if h['role'] == 'doctor'])}")
        print(f"Scenario: {self.patient.current_scenario['scenario_name']}")
        
        scene_info = self.patient.get_current_scene_info()
        print(f"Completed scenes: {scene_info['scene_number']}/{scene_info['total_scenes']}")
        
        print("\nThank you for practicing!")
        print("="*70 + "\n")

def main():
    """Main entry point"""
    print("\n" + "="*70)
    print("MEDICAL COMMUNICATION SIMULATOR")
    print("Llama + RAG + CLEAR Rubric Evaluation")
    print("="*70)
    
    # Check for model path (optional now)
    model_path = None
    if len(sys.argv) > 1 and not sys.argv[1].startswith('--'):
        model_path = sys.argv[1]
    
    use_voice = '--voice' in sys.argv
    
    # Check if model exists if path provided
    if model_path and not Path(model_path).exists():
        # It might be a HF model ID, so we don't strictly enforce file existence
        # unless it looks like a file path
        if "/" in model_path and not model_path.startswith("meta-llama"):
             print(f"\n⚠️  Warning: Model file not found: {model_path}")
             print("Assuming this is a Hugging Face model ID or you intended to use the API default.")
    
    # Initialize pipeline
    try:
        pipeline = MedicalSimulatorPipeline(model_path, use_whisper=use_voice)
    except Exception as e:
        print(f"\n❌ Error initializing pipeline: {e}")
        print("\nMake sure all dependencies are installed:")
        print("  python setup_simulator.py")
        sys.exit(1)
    
    # Start simulation
    try:
        pipeline.start_simulation()
    except KeyboardInterrupt:
        print("\n\n👋 Simulation interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during simulation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
