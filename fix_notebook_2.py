import json

path = '/Users/janvi/Desktop/Scrypta/3_bwa_researcher.ipynb'
with open(path, 'r') as f:
    data = json.load(f)

for cell in data['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        for i, line in enumerate(source):
            if "from langchain_tavily import TavilySearchResults" in line:
                source[i] = line.replace("TavilySearchResults", "TavilySearch")
            elif "tool = TavilySearchResults(" in line:
                source[i] = line.replace("TavilySearchResults", "TavilySearch")

with open(path, 'w') as f:
    json.dump(data, f, indent=1)
