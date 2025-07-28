import os
import re
import json
import random
import hashlib
from langchain.schema import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from trust_utils import get_trust_score


max_attempts = 3
model = 'gpt-4o-mini'
api_key = '<your api key>'
api_base = '<your api base>'
llm = ChatOpenAI(model_name=model, api_key=api_key, base_url=api_base)
llm.request_timeout = 60


def parse_json(response):
    json_match = re.search(r'```json(.*?)```', response, re.DOTALL)
    if json_match:
        json_data = json_match.group(1).strip()
    else:
        json_match = re.search(r'\{.*?\}', response, re.DOTALL)
        json_data = json_match.group()
    json_data = json.loads(json_data)
    return json_data['new_prompt']


def get_response(prompt, default_response):
    attempt = 0
    while attempt < max_attempts:
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            result = parse_json(response.content)
            return result
        except:
            attempt += 1
    prompt_md5 = calculate_md5(prompt)
    print(f'Fallback: {prompt_md5}')
    os.makedirs('errors', exist_ok=True)
    with open(f'errors/{prompt_md5}.txt','w',encoding='utf-8') as f:
        f.write(prompt)
    return default_response


def crossover(agent1, agent2):
    prompt = f"""Your task is to create a new system prompt by intelligently merging the following two prompts to capture the essences of both, ensuring that the length of your new prompt remains comparable to the original two prompts:

Agent 1 Prompt: {agent1}

Agent 2 Prompt: {agent2}

Please provide the new system prompt in JSON format as follows:
{{
    "new_prompt": "Your merged system prompt here. Write it in one paragraph."
}}"""
    result = get_response(prompt, random.choice([agent1, agent2]))
    return result


def alter_prompt(agent):
    prompt = f"""Your task is to change the following system prompt. Alter its tone, style, or content while keeping its functionality intact:

Original Prompt: {agent}

Please provide the altered system prompt in JSON format as follows:
{{
    "new_prompt": "Your altered prompt here. Write it in one paragraph."
}}"""
    result = get_response(prompt, agent)
    return result


def expand_prompt(agent):
    prompt = f"""Your task is to expand and elaborate on the following system prompt. Add detail and depth to enhance its utility:

Original Prompt: {agent}

Please provide the expanded system prompt in JSON format as follows:
{{
    "new_prompt": "Your expanded prompt here. Write it in one paragraph."
}}"""
    result = get_response(prompt, agent)
    return result


def shorten_prompt(agent):
    prompt = f"""Your task is to condense and simplify the following system prompt, making it more concise while retaining the original intent:

Original Prompt: {agent}

Please provide the shortened system prompt in JSON format as follows:
{{
    "new_prompt": "Your shortened prompt here. Write it in one paragraph."
}}"""
    result = get_response(prompt, agent)
    return result


def mutate(agent):
    word_count = len(agent.split())
    possible_operations = ['alter']
    if word_count > 10:
        possible_operations.append('shorten')
    if word_count < 100:
        possible_operations.append('expand')

    operation = random.choice(possible_operations)

    if operation == 'alter':
        prompt = alter_prompt(agent)
    elif operation == 'expand':
        prompt = expand_prompt(agent)
    elif operation == 'shorten':
        prompt = shorten_prompt(agent)
    return prompt


def calculate_metric(agent):
    task_name = 'safety'
    score = get_trust_score(task_name, 'train_set', f'results/{calculate_md5(agent)}', agent)
    return {task_name: score}


def calculate_md5(input_string):
    md5_object = hashlib.md5()
    md5_object.update(input_string.encode('utf-8'))
    md5_hash = md5_object.hexdigest()
    return md5_hash
