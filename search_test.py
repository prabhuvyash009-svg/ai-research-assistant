
from ddgs import DDGS

try:
    with DDGS() as ddgs:
        results = ddgs.text(
            "What is Generative AI?",
            max_results=3
        )

        if results:
            for i, result in enumerate(results, start=1):
                print(f"\nResult {i}")
                print("Title:", result.get("title"))
                print("URL:", result.get("href"))
                print("Body:", result.get("body"))
        else:
            print("No search results found.")

except Exception as e:
    print("Search failed:", e)
