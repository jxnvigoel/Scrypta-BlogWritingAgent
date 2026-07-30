import json

path = '/Users/janvi/Desktop/Scrypta/3_bwa_researcher.ipynb'
with open(path, 'r') as f:
    data = json.load(f)

for cell in data['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        for i, line in enumerate(source):
            if "from langchain_community.tools.tavily_search import TavilySearchResults" in line:
                source[i] = line.replace("langchain_community.tools.tavily_search", "langchain_tavily")
            elif "- Output 3–10 high-signal queries.\\n" in line:
                source[i] = line.replace("3–10", "1-2")
            elif "take the first 10 queries" in line:
                source[i] = line.replace("10 queries", "2 queries")
            elif 'queries = (state.get("queries", []) or [])\n' in line:
                source[i] = line.replace('queries = (state.get("queries", []) or [])', 'queries = (state.get("queries", []) or [])[:2]')
            elif "max_results = 6" in line:
                source[i] = line.replace("6", "2")

with open(path, 'w') as f:
    json.dump(data, f, indent=1)
