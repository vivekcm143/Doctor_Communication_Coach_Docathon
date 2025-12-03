"""
Patient Simulator Module
Llama acts as patient/family member in medical scenarios
"""

import json
import random
from pathlib import Path

class PatientSimulator:
    def __init__(self, llama_controller, scenarios_path="all_scenarios_CLEAR.json"):
        """
        Initialize patient simulator
        
        Args:
            llama_controller: LlamaController instance
            scenarios_path: Path to scenarios JSON file
        """
        # Resolve path relative to this script if it's a relative path
        if not Path(scenarios_path).is_absolute():
            scenarios_path = Path(__file__).parent / scenarios_path
            
        self.llama = llama_controller
        self.scenarios = self.load_scenarios(scenarios_path)
        self.current_scenario = None
        self.current_scene_idx = 0
        self.conversation_history = []
        
        print(f"[OK] Patient Simulator initialized with {len(self.scenarios)} scenarios\n")
    
    def load_scenarios(self, path):
        """Load scenarios from JSON"""
        if not Path(path).exists():
            print(f"[WARN] Scenarios file not found: {path}")
            return []
        
        with open(path, 'r', encoding='utf-8') as f:
            scenarios = json.load(f)
        
        print(f"[INFO] Loaded {len(scenarios)} scenarios")
        return scenarios
    
    def list_scenarios(self):
        """List available scenarios"""
        print("\nAvailable Scenarios:")
        print("=" * 60)
        for i, scenario in enumerate(self.scenarios, 1):
            print(f"{i}. {scenario['scenario_id']}: {scenario['scenario_name']}")
            print(f"   Context: {scenario['clinical_context'][:80]}...")
        print("=" * 60)
    
    def select_scenario(self, scenario_id=None, scenario_index=None):
        """
        Select a scenario to simulate
        
        Args:
            scenario_id: Specific scenario ID to select
            scenario_index: Index in scenarios list (1-based)
        
        Returns:
            Selected scenario dict
        """
        if scenario_id:
            self.current_scenario = next(
                (s for s in self.scenarios if s['scenario_id'] == scenario_id),
                None
            )
        elif scenario_index is not None:
            if 1 <= scenario_index <= len(self.scenarios):
                self.current_scenario = self.scenarios[scenario_index - 1]
            else:
                print(f"[WARN] Invalid index. Choose 1-{len(self.scenarios)}")
                return None
        else:
            # Random selection
            self.current_scenario = random.choice(self.scenarios)
        
        if self.current_scenario:
            self.current_scene_idx = 0
            self.conversation_history = []
            print(f"\n[OK] Selected: {self.current_scenario['scenario_name']}")
            print(f"   Context: {self.current_scenario['clinical_context']}\n")
        
        return self.current_scenario
    
    def get_patient_prompt(self, doctor_response=None):
        """Create prompt for patient role"""
        scenario = self.current_scenario
        scene = scenario['scenes'][self.current_scene_idx]
        
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are roleplaying as a patient's family member in a medical scenario. Stay in character and respond naturally.

**Scenario**: {scenario['scenario_name']}
**Clinical Context**: {scenario['clinical_context']}
**Your Role**: {scene['family_member_role']}
**Scene Type**: {scene['scene_type']}

**Instructions**:
- Respond as this family member would, showing appropriate emotions
- Keep responses concise (2-3 sentences maximum)
- Ask questions this person would naturally ask
- Show anxiety, fear, confusion, or other relevant emotions
- Do NOT break character or mention you're an AI

<|eot_id|><|start_header_id|>user<|end_header_id|>

"""
        
        if not doctor_response:
            # First turn - use opening line
            prompt += f"Start the conversation with this line:\n\"{scene['family_member_opening_line']}\"\n\nJust say this line naturally."
        else:
            # Subsequent turns
            prompt += f"The doctor just said:\n\"{doctor_response}\"\n\n"
            prompt += "Respond as the family member. Keep it brief (1-2 sentences) and natural. Do not repeat instructions."
        
        prompt += "\n\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        
        return prompt
    
    def generate_patient_response(self, doctor_response=None):
        """Generate patient's response"""
        if not self.current_scenario:
            return "Error: No scenario selected"
        
        if self.current_scene_idx == 0 and not doctor_response:
            # First turn - return opening line directly
            scene = self.current_scenario['scenes'][0]
            response = scene['family_member_opening_line']
        else:
            # Generate using Llama
            prompt = self.get_patient_prompt(doctor_response)
            response = self.llama.generate(
                prompt,
                max_tokens=150,
                temperature=0.8  # Higher temp for more natural variation
            )
        
        # Store in history
        self.conversation_history.append({
            'role': 'patient',
            'text': response
        })
        
        if doctor_response:
            self.conversation_history.append({
                'role': 'doctor',
                'text': doctor_response
            })
        
        return response
    
    def advance_scene(self):
        """Move to next scene in scenario"""
        if self.current_scene_idx < len(self.current_scenario['scenes']) - 1:
            self.current_scene_idx += 1
            scene = self.current_scenario['scenes'][self.current_scene_idx]
            print(f"\n[INFO] Advanced to scene: {scene['scene_type']}")
            print(f"   Family role: {scene['family_member_role']}\n")
            return True
        return False
    
    def get_current_scene_info(self):
        """Get information about current scene"""
        if not self.current_scenario:
            return None
        
        scene = self.current_scenario['scenes'][self.current_scene_idx]
        return {
            'scene_id': scene['scene_id'],
            'scene_type': scene['scene_type'],
            'family_role': scene['family_member_role'],
            'scene_number': self.current_scene_idx + 1,
            'total_scenes': len(self.current_scenario['scenes'])
        }

# Test the patient simulator
if __name__ == "__main__":
    from llama_controller import LlamaController
    import sys
    
    # Parse arguments (model path is now optional)
    model_path = None
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        print("No model path provided, using default Hugging Face model.")
    
    print("="*60)
    print("Testing Patient Simulator")
    print("="*60 + "\n")
    
    # Initialize
    llama = LlamaController(model_path, n_gpu_layers=0)
    patient = PatientSimulator(llama)
    
    # List scenarios
    patient.list_scenarios()
    
    # Select first scenario
    patient.select_scenario(scenario_index=1)
    
    # Get first patient response
    print("\n--- First Patient Response ---")
    response = patient.generate_patient_response()
    print(f"Patient: {response}")
    
    # Simulate doctor response
    print("\n--- After Doctor Responds ---")
    doctor_says = "I understand your concern. Let me explain the situation clearly."
    response = patient.generate_patient_response(doctor_says)
    print(f"Patient: {response}")
    
    print("\n[OK] Patient Simulator Test Complete")
