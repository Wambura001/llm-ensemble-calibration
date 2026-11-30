import requests
import re

class OllamaEnsembleManager:
    """
    Manages communication with local Ollama model instances.
    Separates 'Worker Nodes' (which generate answers) from an independent 
    'Judge Node' (which audits against RAG context and verifies logic).
    """
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.api_url = f"{base_url}/api/generate"
        self.worker_models = ["llama3.2:1b", "phi3", "gemma2:2b"]
        self.judge_model = "qwen2.5:3b"

    def query_single_model(self, model_name: str, prompt: str, temperature: float = 0.2) -> str:
        """Dispatches a single HTTP POST request to a designated local model."""
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        }
        try:
            response = requests.post(self.api_url, json=payload, timeout=45)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except requests.exceptions.RequestException as e:
            return f"Error executing inference on {model_name}: {str(e)}"

    def get_ensemble_responses(self, user_query: str, rag_context: str = "") -> dict:
        """
        Grounds the user query ONLY if valid RAG context exists. 
        Otherwise, sends the clean, unpolluted prompt to the worker models.
        """
        results = {}
        
        if rag_context.strip():
            grounded_prompt = (
                f"Answer the question concisely using ONLY the verified facts below.\n\n"
                f"VERIFIED CONTEXT:\n{rag_context}\n\n"
                f"QUESTION: {user_query}\n"
                f"ANSWER:"
            )
        else:
            # Clean prompt without polluting workers with "NO_RELEVANT_CONTEXT"
            grounded_prompt = f"Answer concisely and accurately: {user_query}"

        for model in self.worker_models:
            answer = self.query_single_model(model, grounded_prompt, temperature=0.2)
            if "Error executing inference" in answer or not answer:
                continue
            results[model] = answer
            
        return results

    def _symbolic_letter_check(self, user_query: str) -> str:
        """
        Neuro-Symbolic Helper: If the user asks to count a specific letter in a word,
        computes deterministic ground truth in Python so the Judge cannot hallucinate.
        """
        match = re.search(r"letter\s+['\"]?([a-zA-Z])['\"]?\s+.*word\s+['\"]?([a-zA-Z]+)['\"]?", user_query.lower())
        if match:
            target_char = match.group(1)
            target_word = match.group(2)
            count = target_word.count(target_char)
            spelled = "-".join(list(target_word.upper()))
            return (
                f"SYMBOLIC VERIFICATION FACT: Spelling out '{target_word}' letter-by-letter gives "
                f"[{spelled}]. The exact deterministic count of letter '{target_char}' is {count}."
            )
        return ""

    def resolve_and_synthesize(self, user_query: str, rag_context: str, worker_responses: dict, is_calibrated: bool) -> dict:
        """
        Hybrid Neuro-Symbolic Judge (Qwen 2.5):
        Synthesizes the final verified answer using RAG sources, symbolic checks, 
        and worker audit comparisons.
        """
        compiled_answers = "\n".join(
            [f"- Worker [{name}]: {ans}" for name, ans in worker_responses.items()]
        )
        
        symbolic_fact = self._symbolic_letter_check(user_query)

        if rag_context.strip():
            evidence_block = f"VERIFIED WEB/WIKIPEDIA CONTEXT:\n{rag_context}"
        elif symbolic_fact:
            evidence_block = f"DETERMINISTIC PYTHON VERIFICATION:\n{symbolic_fact}"
        else:
            evidence_block = "EXTERNAL CONTEXT: None. Rely on strict step-by-step logical verification."

        judge_prompt = (
            f"You are TrustShield's Impartial Verification Judge. Provide a clear, accurate, "
            f"and authoritative answer to the USER QUESTION.\n\n"
            f"RULES:\n"
            f"1. Trust the EVIDENCE BLOCK above all else. If worker models contradict the EVIDENCE BLOCK, "
            f"explicitly state that the worker models made an error and give the verified truth.\n"
            f"2. Be direct, concise, and helpful.\n\n"
            f"USER QUESTION: {user_query}\n\n"
            f"{evidence_block}\n\n"
            f"WORKER MODEL DRAFTS:\n{compiled_answers}\n\n"
            f"FINAL VERIFIED ANSWER:"
        )
        
        final_answer = self.query_single_model(self.judge_model, judge_prompt, temperature=0.0)
        
        return {
            "final_answer": final_answer,
            "resolution_mode": "Consensus Audited" if is_calibrated else "Neuro-Symbolic & RAG Recovery"
        }
