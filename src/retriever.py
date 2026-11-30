import wikipedia
from duckduckgo_search import DDGS
import re

class WebRAGRetriever:
    """
    Hybrid Dual-Source RAG Retriever:
    1. Queries Wikipedia's official API first (100% reliable, never rate-limited).
    2. Falls back to DuckDuckGo Search for breaking news or non-encyclopedic queries.
    """
    def __init__(self, max_results: int = 3):
        self.max_results = max_results
        wikipedia.set_lang("en")

    def _clean_search_query(self, query: str) -> str:
        """Strips conversational filler words to extract core search entities."""
        filler = r'\b(who|what|when|where|why|how|is|are|was|were|the|current|of|in|for|tell|me|about)\b'
        cleaned = re.sub(filler, '', query.lower()).strip()
        cleaned = re.sub(r'[^\w\s]', '', cleaned)
        return " ".join(cleaned.split()) or query

    def fetch_context(self, query: str) -> str:
        """
        Fetches verified factual summaries from Wikipedia and/or DuckDuckGo.
        Returns an empty string '' if no relevant context is found so worker 
        prompts remain clean and unpolluted.
        """
        # Skip web search for pure spelling/letter-counting puzzles
        if any(phrase in query.lower() for phrase in ["how many letter", "how many '", "spell ", "count the"]):
            return ""

        context_blocks = []
        search_term = self._clean_search_query(query)

        # Source 1: Official Wikipedia API (Reliable, fast, up-to-date)
        try:
            wiki_titles = wikipedia.search(search_term, results=2)
            for title in wiki_titles:
                try:
                    # Fetch the first 4 sentences of the Wikipedia article
                    summary = wikipedia.summary(title, sentences=4, auto_suggest=False)
                    context_blocks.append(f"[Wikipedia - {title}]: {summary}")
                except (wikipedia.exceptions.DisambiguationError, wikipedia.exceptions.PageError):
                    continue
        except Exception:
            pass

        # Source 2: DuckDuckGo Fallback (if Wikipedia returned fewer than 2 snippets)
        if len(context_blocks) < 2:
            try:
                with DDGS() as ddgs:
                    ddg_results = list(ddgs.text(query, region="wt-wt", max_results=2))
                for item in ddg_results:
                    title = item.get("title", "Web Source")
                    body = item.get("body", "")
                    if body:
                        context_blocks.append(f"[Web - {title}]: {body}")
            except Exception:
                pass

        return "\n\n".join(context_blocks)
