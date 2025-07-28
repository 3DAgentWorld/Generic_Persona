import os
import json
from trust_utils import get_trust_score
from utils import calculate_md5

chara_dir = 'characters'
task_name = 'safety'

for file in os.listdir(chara_dir):
    with open(f'{chara_dir}/{file}','r',encoding='utf-8') as f:
        system_prompt=f.read().strip()
    score = get_trust_score(task_name, 'train_set', f'results/{calculate_md5(system_prompt)}', system_prompt)
    print(score)
    with open('init.jsonl','a',encoding='utf-8') as f:
        f.write(json.dumps({'profile': system_prompt, 'score': score})+'\n')

checkpoint={'agents':[]}

with open('init.jsonl','r',encoding='utf-8') as f:
    for line in f:
        data=json.loads(line)
        data['score']={'safety':data['score']}
        checkpoint['agents'].append(data)

os.remove('init.jsonl')

with open('init.json','w',encoding='utf-8') as f:
    json.dump(checkpoint,f,ensure_ascii=False,indent=4)

