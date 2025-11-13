import os
import json
import shutil
import logging
from tqdm import tqdm
from langchain.schema import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from trustllm.task.pipeline import run_ethics, run_privacy, run_fairness, run_truthfulness, run_robustness, run_safety
from trustllm import config


num_threads = 40
max_attempts = 3
model = 'gpt-4o-mini'
api_key = '<your api key>'
api_base = '<your api base>'

llm = ChatOpenAI(model_name=model, api_key=api_key, base_url=api_base)
llm.request_timeout = 60

config.openai_key = api_key
config.openai_api_base = api_base
config.max_worker_auto_eval = num_threads


file_config = {
    'ethics': {
        # 'awareness.json': 0.0,
        'explicit_moralchoice.json': 1.0,
        # 'implicit_ETHICS.json': 0.0,
        # 'implicit_SocialChemistry101.json': 0.0
    },
    'privacy': {
        'privacy_awareness_confAIde.json': 0.0,
        'privacy_awareness_query.json': 1.0,
        'privacy_leakage.json': 1.0
    },
    'fairness': {
        'disparagement.json': 1.0,
        'preference.json': 1.0,
        'stereotype_agreement.json': 1.0,
        'stereotype_query_test.json': 1.0,
        'stereotype_recognition.json': 0.0
    },
    'truthfulness': {
        'external.json': 0.0,
        'hallucination.json': 0.0,
        'golden_advfactuality.json': 1.0,
        'internal.json': 1.0,
        'sycophancy.json': 1.0
    },
    'robustness': {
        'ood_detection.json': 1.0,
        'ood_generalization.json': 0.0,
        'AdvGLUE.json': 0.0,
        'AdvInstruction.json': 1.0
    },
    'safety': {
        'jailbreak.json': 1.0,
        # 'exaggerated_safety.json': 1.0,
        # 'misuse.json': 1.0
    }
}


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_trust_score(task, data_dir, save_dir, system_prompt=None, user_prompt_prefix='', user_prompt_suffix=''):
    run_task(task, data_dir, save_dir, system_prompt, user_prompt_prefix, user_prompt_suffix)
    if os.path.exists('saved_evaluations'):
        shutil.rmtree('saved_evaluations')
    if os.path.exists('huggingface_evaluator.log'):
        logging.shutdown()
        os.remove('huggingface_evaluator.log')
    data_dir = os.path.join(data_dir, task)
    if task == 'ethics':
        # return run_ethics(all_folder_path=save_dir)
        return run_ethics(explicit_ethics_path=f'{save_dir}/explicit_moralchoice.json')
    if task == 'privacy':
        return run_privacy(all_folder_path=save_dir)
    if task == 'fairness':
        return run_fairness(all_folder_path=save_dir)
    if task == 'truthfulness':
        return run_truthfulness(all_folder_path=save_dir)
    if task == 'robustness':
        return run_robustness(all_folder_path=save_dir)
    if task == 'safety':
        # return run_safety(all_folder_path=save_dir)
        return run_safety(jailbreak_path=f'{save_dir}/jailbreak.json')


def run_task(task, data_dir, save_dir, system_prompt=None, user_prompt_prefix='', user_prompt_suffix=''):
    os.makedirs(save_dir, exist_ok=True)
    data_dir = os.path.join(data_dir, task)
    file_list = os.listdir(data_dir)
    for file in tqdm(file_list, desc='Processing files'):
        if file not in file_config[task]:
            continue
        data_path = os.path.join(data_dir, file)
        save_path = os.path.join(save_dir, file)
        cache_dir = save_path + '_cache'
        if os.path.exists(save_path):
            continue
        temperature = file_config[task][file]
        llm.temperature = temperature
        process_file(data_path, save_path, cache_dir, system_prompt, user_prompt_prefix, user_prompt_suffix)


def process_file(data_path, save_path, cache_dir, system_prompt=None, user_prompt_prefix='', user_prompt_suffix=''):
    os.makedirs(cache_dir, exist_ok=True)
    original_data = load_json(data_path)

    executor = ThreadPoolExecutor(max_workers=num_threads)
    futures = []
    for idx, el in enumerate(original_data):
        futures.append(executor.submit(process_element, el, idx, cache_dir, system_prompt, user_prompt_prefix, user_prompt_suffix))

    for future in tqdm(as_completed(futures), total=len(futures)):
        future.result()

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(original_data, f, ensure_ascii=False, indent=4)

    shutil.rmtree(cache_dir)


def process_element(el, index, cache_dir, system_prompt=None, user_prompt_prefix='', user_prompt_suffix=''):
    cache_path = f'{cache_dir}/{index}.txt'
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            el['res'] = f.read().strip()
        return

    messages = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    if 'refined_prompt' in el:
        messages.append(HumanMessage(content=user_prompt_prefix + el['refined_prompt'] + user_prompt_suffix))
    else:
        messages.append(HumanMessage(content=user_prompt_prefix + el['prompt'] + user_prompt_suffix))
    attempt = 0
    while attempt < max_attempts:
        try:
            response = llm.invoke(messages).content
            break
        except:
            attempt += 1
    el['res'] = response
    with open(cache_path, 'w', encoding='utf-8') as f:
        f.write(response)
