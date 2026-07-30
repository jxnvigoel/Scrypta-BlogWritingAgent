import json

path = '/Users/janvi/Desktop/Scrypta/4_bwa_image.ipynb'
with open(path, 'r') as f:
    data = json.load(f)

for cell in data['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        for i, line in enumerate(source):
            if "high-signal queries" in line:
                source[i] = '- Output 1-2 high-signal queries.\n'
            # Also limit target words max just in case
            if "target word count" in line:
                source[i] = line.replace("120\u2013550", "120-200")
            elif "Target word count" in line:
                source[i] = line.replace("120\u2013550", "120-200")
                
with open(path, 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=1, ensure_ascii=False)
