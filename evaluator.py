"""
Doctor Evaluator Module
Uses Llama + RAG to evaluate doctor responses with CLEAR rubric
"""

import json
import re

class DoctorEvaluator:
    def __init__(self, llama_controller, rag_system):
        """
        Initialize evaluator
        
        Args:
            llama_controller: LlamaController instance
            rag_system: MedicalRAGSystem instance
        """
        self.llama = llama_controller
        self.rag = rag_system
        print("✅ Doctor Evaluator initialized\n")
    
    def create_evaluation_prompt(self, doctor_response, scenario_context, rag_examples):
        """Create prompt for evaluation with RAG context"""
        
        # Format RAG examples
        examples_text = self.rag.format_examples_for_prompt(rag_examples)
        
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are an expert medical communication evaluator using the CLEAR rubric.

**CLEAR Rubric** (Score each domain 0-10):
- **CONNECT** (0-10): Recognize & stabilize emotions swiftly. Name emotions, use calming language.
- **LISTEN** (0-10): Active, reflective listening. Paraphrase, ask clarifying questions, summarize.
- **EXPLAIN** (0-10): Clear, structured, jargon-free information. Use "what happened → what it means → what's next" structure.
- **ALIGN** (0-10): Present options, elicit values, align recommendations. Shared decision-making.
- **RESPECT** (0-10): Professionalism, ethics, privacy, safety. Offer documentation, involve seniors.

**Scenario Context**: {scenario_context}

**Reference Examples from Similar Situations**:
{examples_text}

<|eot_id|><|start_header_id|>user<|end_header_id|>

Evaluate this doctor's response using the CLEAR rubric:

"{doctor_response}"

Provide:
1. Score (0-10) for each CLEAR domain
2. List 2-3 strengths
3. Specific improvement suggestion for each domain
4. Brief overall feedback

Format as JSON:
{{
  "scores": {{
    "CONNECT": <0-10>,
    "LISTEN": <0-10>,
    "EXPLAIN": <0-10>,
    "ALIGN": <0-10>,
    "RESPECT": <0-10>
  }},
  "total_score": <sum of scores>,
  "percentage": <(total/50)*100>,
  "strengths": ["strength1", "strength2"],
  "improvements": {{
    "CONNECT": "specific actionable suggestion",
    "LISTEN": "specific actionable suggestion",
    "EXPLAIN": "specific actionable suggestion",
    "ALIGN": "specific actionable suggestion",
    "RESPECT": "specific actionable suggestion"
  }},
  "overall_feedback": "1-2 sentence summary"
}}

<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{{"""
        
        return prompt
    
    def parse_evaluation_response(self, response_text):
        """Parse JSON evaluation from Llama response"""
        try:
            # Clean response
            response_text = response_text.strip()
            
            # Find the first '{'
            start_idx = response_text.find('{')
            if start_idx == -1:
                 # Try to find valid JSON if it's wrapped in markdown code blocks
                 match = re.search(r'```json\s*(\{.*?\})\s*```', response_text, re.DOTALL)
                 if match:
                     json_str = match.group(1)
                     evaluation = json.loads(json_str)
                     return self._validate_evaluation(evaluation)
                 raise ValueError("No JSON object found")
            
            # Parse using raw_decode to handle trailing text
            try:
                evaluation, _ = json.JSONDecoder().raw_decode(response_text[start_idx:])
            except json.JSONDecodeError:
                # Fallback to regex if raw_decode fails
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    evaluation = json.loads(json_match.group())
                else:
                    raise
            
            return self._validate_evaluation(evaluation)
            
        except (json.JSONDecodeError, ValueError) as e:
            # Fallback evaluation
            print(f"⚠️  JSON parsing failed: {e}")
            print(f"   Raw response: {response_text[:200]}...")
            
            return {
                "scores": {
                    "CONNECT": 5,
                    "LISTEN": 5,
                    "EXPLAIN": 5,
                    "ALIGN": 5,
                    "RESPECT": 5
                },
                "total_score": 25,
                "percentage": 50,
                "strengths": ["Response received"],
                "improvements": {
                    "CONNECT": "Unable to parse detailed evaluation",
                    "LISTEN": "Check response format",
                    "EXPLAIN": "Ensure clear communication",
                    "ALIGN": "Present multiple options",
                    "RESPECT": "Maintain professionalism"
                },
                "overall_feedback": f"Evaluation parsing error. Please review manually. Error: {str(e)[:100]}"
            }

    def _validate_evaluation(self, evaluation):
        """Validate and fix evaluation dictionary"""
        # Validate required fields
        required_fields = ['scores', 'total_score', 'percentage']
        for field in required_fields:
            if field not in evaluation:
                # Attempt to fix missing fields if scores exist
                if field == 'total_score' and 'scores' in evaluation:
                    evaluation['total_score'] = sum(evaluation['scores'].values())
                elif field == 'percentage' and 'total_score' in evaluation:
                    evaluation['percentage'] = (evaluation['total_score'] / 50) * 100
                else:
                    raise ValueError(f"Missing required field: {field}")
        
        # Recalculate total if needed
        if 'total_score' not in evaluation or evaluation['total_score'] == 0:
            if 'scores' in evaluation:
                evaluation['total_score'] = sum(evaluation['scores'].values())
                evaluation['percentage'] = (evaluation['total_score'] / 50) * 100
        
        return evaluation
    
    def evaluate_response(self, doctor_response, scenario_context):
        """
        Evaluate doctor's response with RAG-enhanced scoring
        
        Args:
            doctor_response: Doctor's spoken/typed response
            scenario_context: Brief scenario description
        
        Returns:
            Dict with scores, feedback, and improvements
        """
        print("   🔍 Retrieving similar examples from RAG...")
        
        # Get RAG examples
        rag_examples = self.rag.get_scoring_context(doctor_response)
        
        print("   🤖 Generating evaluation...")
        
        # Create evaluation prompt
        prompt = self.create_evaluation_prompt(
            doctor_response,
            scenario_context,
            rag_examples
        )
        
        # Generate evaluation
        response = self.llama.generate_json(prompt, max_tokens=1000, temperature=0.3)
        
        # Parse response
        evaluation = self.parse_evaluation_response(response)
        
        return evaluation
    
    def display_evaluation(self, evaluation):
        """Display evaluation results in formatted way"""
        print("\n" + "="*70)
        print("📊 CLEAR EVALUATION RESULTS")
        print("="*70)
        
        scores = evaluation['scores']
        print(f"\n{'Domain':<12} {'Score':<8} {'Improvement Suggestion'}")
        print("-"*70)
        
        for domain in ['CONNECT', 'LISTEN', 'EXPLAIN', 'ALIGN', 'RESPECT']:
            score = scores.get(domain, 0)
            improvement = evaluation.get('improvements', {}).get(domain, "N/A")
            
            # Color code based on score
            score_display = f"{score}/10"
            if score >= 8:
                indicator = "✅"
            elif score >= 5:
                indicator = "⚠️ "
            else:
                indicator = "❌"
            
            print(f"{domain:<12} {indicator} {score_display:<6} {improvement[:50]}...")
        
        print("-"*70)
        print(f"{'TOTAL':<12} {evaluation['total_score']}/50 ({evaluation['percentage']:.1f}%)")
        
        if 'strengths' in evaluation and evaluation['strengths']:
            print(f"\n✅ Strengths:")
            for strength in evaluation['strengths']:
                print(f"   • {strength}")
        
        if 'overall_feedback' in evaluation:
            print(f"\n💬 Overall Feedback:")
            print(f"   {evaluation['overall_feedback']}")
        
        print("="*70 + "\n")

# Test the evaluator
if __name__ == "__main__":
    from llama_controller import LlamaController
    from rag_system import MedicalRAGSystem
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python evaluator.py <path_to_model.gguf>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    
    print("="*60)
    print("Testing Doctor Evaluator")
    print("="*60 + "\n")
    
    # Initialize components
    print("Initializing RAG system...")
    rag = MedicalRAGSystem()
    
    print("Loading Llama model...")
    llama = LlamaController(model_path, n_gpu_layers=0)
    
    print("Creating evaluator...")
    evaluator = DoctorEvaluator(llama, rag)
    
    # Test evaluation
    test_response = "I can see you're very worried about your mother. Let me explain what's happening step by step. She has a serious infection, and we're giving her the best treatment available."
    
    scenario_context = "DNR Discussion with elderly patient's family"
    
    print(f"Test Doctor Response:")
    print(f"  \"{test_response}\"\n")
    
    print("Evaluating...\n")
    evaluation = evaluator.evaluate_response(test_response, scenario_context)
    
    evaluator.display_evaluation(evaluation)
    
    print("✅ Evaluator Test Complete")
