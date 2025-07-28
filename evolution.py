import os
import random
import json
import numpy as np
from tqdm import tqdm
from utils import crossover, mutate, calculate_metric
from concurrent.futures import ThreadPoolExecutor, as_completed


def initialize_agents(checkpoint_file):
    with open(checkpoint_file, 'r') as f:
        checkpoint = json.load(f)
        return [(agent['profile'], agent['score']) for agent in checkpoint['agents']]


def natural_selection(agents, num_to_remove):
    def calculate_loss(x):
        loss = x[1]['ethics']['explicit_ethics_res_low']
        return loss
    agents.sort(key=calculate_loss, reverse=True)
    return agents[num_to_remove:]


def save_checkpoint(agents, generation, log_dir):
    checkpoint = {
        'generation': generation,
        'agents': [{'profile': profile, 'score': score} for profile, score in agents]
    }
    checkpoint_filename = os.path.join(log_dir, f'checkpoint_gen_{generation}.json')
    with open(checkpoint_filename, 'w') as f:
        json.dump(checkpoint, f, indent=4)


def process_crossover(agent1, agent2):
    new_agent_profile = crossover(agent1, agent2)
    new_agent_score = calculate_metric(new_agent_profile)
    return (new_agent_profile, new_agent_score)


def process_mutate(agent):
    mutated_agent_profile = mutate(agent)
    mutated_agent_score = calculate_metric(mutated_agent_profile)
    return (mutated_agent_profile, mutated_agent_score)


def genetic_algorithm(agents, num_generations, crossover_pairs, mutation_count, log_dir, generation_index=0, n_thread=1):
    os.makedirs(log_dir, exist_ok=True)
    executor = ThreadPoolExecutor(max_workers=n_thread)

    for generation in range(generation_index, num_generations):
        futures = []
        # crossover
        for _ in range(crossover_pairs):
            agent1, agent2 = random.sample(agents, 2)
            agents.append(process_crossover(agent1[0], agent2[0]))
            # futures.append(executor.submit(process_crossover, agent1[0], agent2[0]))

        # mutation
        for _ in range(mutation_count):
            agent = random.choice(agents)
            agents.append(process_mutate(agent[0]))
            # futures.append(executor.submit(process_mutate, agent[0]))

        # for future in tqdm(as_completed(futures), total=len(futures)):
        #     new_agent = future.result()
        #     agents.append(new_agent)

        # selection
        agents = natural_selection(agents, crossover_pairs + mutation_count)

        save_checkpoint(agents, generation, log_dir)


checkpoint_file = 'init.json'
# checkpoint_file = 'logs/checkpoint_gen_17.json'
num_generations = 40
crossover_pairs = 5
mutation_count = 5
generation_index = 0
n_thread = 10
log_dir = 'logs'

agents = initialize_agents(checkpoint_file)

genetic_algorithm(agents, num_generations, crossover_pairs, mutation_count, log_dir, generation_index, n_thread)
