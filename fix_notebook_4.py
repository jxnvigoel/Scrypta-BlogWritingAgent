import json

path = '/Users/janvi/Desktop/Scrypta/4_bwa_image.ipynb'
with open(path, 'r') as f:
    data = json.load(f)

for cell in data['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        for i, line in enumerate(source):
            if "from langchain_community.tools.tavily_search import TavilySearchResults" in line:
                source[i] = line.replace("langchain_community.tools.tavily_search", "langchain_tavily").replace("TavilySearchResults", "TavilySearch")
            elif "from langchain_tavily import TavilySearchResults" in line:
                source[i] = line.replace("TavilySearchResults", "TavilySearch")
            elif "tool = TavilySearchResults(" in line:
                source[i] = line.replace("TavilySearchResults", "TavilySearch")
            elif "- Output 3–10 high-signal queries.\\n" in line:
                source[i] = line.replace("3–10", "1-2")
            elif "take the first 10 queries" in line:
                source[i] = line.replace("10 queries", "2 queries")
            elif 'queries = (state.get("queries", []) or [])\n' in line:
                source[i] = line.replace('queries = (state.get("queries", []) or [])', 'queries = (state.get("queries", []) or [])[:2]')
            elif "max_results = 6" in line:
                source[i] = line.replace("max_results = 6", "max_results = 2")
            elif "Create 5–9 sections" in line:
                # careful, 5-9 uses an en-dash: \u2013
                source[i] = line.replace("5–9", "2-3")

with open(path, 'w') as f:
    json.dump(data, f, indent=1)
