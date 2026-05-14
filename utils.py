import numpy as np

def solutions_to_array(solutions, num_tasks, num_stations, max_stations):
    solutions_array = []
    for solution in solutions:
        a = np.zeros((num_tasks, max_stations))
        for i in range(num_tasks):
            for j in range(num_stations):
                a[i, j] = solution['x'][(i+1, j+1)]
        solutions_array.append(a)
    return np.array(solutions_array)

def array_to_solution(array):
    num_tasks = array.shape[0]
    num_stations = array.shape[1]
    solution = {'x': {}, 'y': {}}
    for i in range(num_tasks):
        for k in range(num_stations):
            solution['x'][(i+1, k+1)] = int(array[i, k])
    for k in range(1, num_stations + 1):
        has_task = any(solution['x'][(i, k)] == 1 for i in range(1, num_tasks + 1))
        solution['y'][k] = 1 if has_task else 0
    return solution

def process_model_output(model_output):
    array = np.zeros_like(model_output)
    max_indices = np.argmax(model_output, axis=1)
    array[np.arange(len(max_indices)), max_indices] = 1
    return array

    # solution = {'x': {}, 'y': {}}
    # for i in range(num_tasks):
    #     for k in range(num_stations):
    #         solution['x'][(i+1, k+1)] = int(fix_solutions[i, k])
    # for k in range(1, num_stations + 1):
    #     has_task = any(solution['x'][(i, k)] == 1 for i in range(1, num_tasks + 1))
    #     solution['y'][k] = 1 if has_task else 0
    # return solution
