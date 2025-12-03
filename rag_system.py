"""
RAG System for Medical Scenarios
Ingests CLEAR scenarios into ChromaDB for retrieval during evaluation
"""

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
from pathlib import Path

class MedicalRAGSystem:
    def __init__(self, csv_path="all_scenarios_CLEAR_RAG.csv", db_path="./chroma_medical_db"):
        """Initialize RAG system with ChromaDB"""
        print("Initializing Medical RAG System...")
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Use sentence transformers for embeddings
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name="medical_scenarios",
            embedding_function=self.embedding_fn
        )
        
        # Load and ingest data if needed
        if Path(csv_path).exists():
            self.ingest_scenarios(csv_path)
        else:
            print(f"⚠️  CSV file not found: {csv_path}")
    
    def ingest_scenarios(self, csv_path):
        """Ingest CSV data into ChromaDB"""
        # Check if already populated
        current_count = self.collection.count()
        if current_count > 0:
            print(f"✅ Collection already has {current_count} documents")
            return
        
        print(f"📥 Loading scenarios from {csv_path}...")
        df = pd.read_csv(csv_path, encoding='utf-8')
        
        # Prepare documents
        documents = df['rag_text'].tolist()
        ids = [f"doc_{i}" for i in range(len(df))]
        
        # Metadata for filtering
        metadatas = []
        for _, row in df.iterrows():
            metadatas.append({
                'scenario_id': str(row['scenario_id']),
                'scene_type': str(row['scene_type']),
                'response_level': str(row['response_level']),
                'total_score': float(row['total_score']),
                'connect_score': float(row['connect_score']),
                'listen_score': float(row['listen_score']),
                'explain_score': float(row['explain_score']),
                'align_score': float(row['align_score']),
                'respect_score': float(row['respect_score'])
            })
        
        # Add to collection in batches
        print(f"📤 Ingesting {len(documents)} scenarios...")
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            batch_meta = metadatas[i:i+batch_size]
            
            self.collection.add(
                documents=batch_docs,
                ids=batch_ids,
                metadatas=batch_meta
            )
            print(f"  Progress: {min(i+batch_size, len(documents))}/{len(documents)}")
        
        print(f"✅ Ingested {len(documents)} scenarios into RAG system\n")
    
    def retrieve_similar_examples(self, query, n_results=3, level_filter=None):
        """Retrieve similar examples for scoring reference"""
        where_filter = None
        if level_filter:
            where_filter = {"response_level": level_filter}
        
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter
        )
        
        return results
    
    def get_scoring_context(self, doctor_response, n_excellent=2, n_neutral=2, n_poor=1):
        """Get scoring context with excellent, neutral, and poor examples"""
        context = {
            'excellent': self.retrieve_similar_examples(
                doctor_response, n_results=n_excellent, level_filter="Excellent"
            ),
            'neutral': self.retrieve_similar_examples(
                doctor_response, n_results=n_neutral, level_filter="Neutral"
            ),
            'poor': self.retrieve_similar_examples(
                doctor_response, n_results=n_poor, level_filter="VeryPoor"
            )
        }
        return context
    
    def format_examples_for_prompt(self, rag_context):
        """Format RAG examples for inclusion in prompt"""
        formatted = []
        
        for level, results in rag_context.items():
            if results['documents'] and results['documents'][0]:
                formatted.append(f"\n{level.upper()} Examples:")
                for i, doc in enumerate(results['documents'][0][:2]):  # Max 2 per level
                    # Extract key parts
                    lines = doc.split('\n')
                    formatted.append(f"  Example {i+1}:")
                    for line in lines[:5]:  # First 5 lines
                        if line.strip():
                            formatted.append(f"    {line.strip()}")
        
        return '\n'.join(formatted)

# Test the RAG system
if __name__ == "__main__":
    print("="*60)
    print("Testing Medical RAG System")
    print("="*60 + "\n")
    
    # Initialize
    rag = MedicalRAGSystem()
    
    # Test query
    test_query = "I can see you're worried about your mother's condition. Let me explain what's happening."
    
    print(f"Test Query: {test_query}\n")
    print("Retrieving similar examples...\n")
    
    context = rag.get_scoring_context(test_query)
    
    print("Results:")
    print("-" * 60)
    for level, results in context.items():
        print(f"\n{level.upper()}:")
        if results['documents'] and results['documents'][0]:
            print(f"  Found {len(results['documents'][0])} examples")
            print(f"  First example preview:")
            print(f"  {results['documents'][0][0][:200]}...")
        else:
            print(f"  No examples found")
    
    print("\n" + "="*60)
    print("✅ RAG System Test Complete")
    print("="*60)
