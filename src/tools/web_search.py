from duckduckgo_search import DDGS


def run_web_search(query: str, max_results: int = 4) -> str:
    """Execute a live web search and return formatted snippets with sources."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        if not results:
            return "No relevant web search results found."

        formatted_results = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "No Title")
            body = item.get("body", "")
            href = item.get("href", "")
            formatted_results.append(
                f"[{idx}] {title}\nSummary: {body}\nSource: {href}"
            )
        return "\n\n".join(formatted_results)
    except Exception as exc:
        return f"Web search error: {str(exc)}"