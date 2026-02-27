import numpy as np
from itertools import product

def dynamic_programming(constants, tp, state_space, value_matrix, schedule=None):
    policy = {}
    state_values = {}

    init_status = tuple([1 for f in range(constants.NUM_FIELDS)])

    for q in state_space:
        t, wt_1, wt, status = q
        policy[q] = constants.NUM_FIELDS

        if t == constants.TIME_LENGTH: 
            status = np.array(status)
            state_values[q] = np.sum(value_matrix[:, t] * status)
            continue
        
        if wt == 0 or sum(status) == 0:
            state_values[q] = tp.matrix[2*wt_1+wt, 2*wt+0] * state_values[(t+1, wt, 0, status)] + tp.matrix[2*wt_1+wt, 2*wt+1] * state_values[(t+1, wt, 1, status)]
            continue

        values = {}   # 行動価値
        for action in schedule[t] if schedule is not None else range(constants.NUM_FIELDS + 1):
            if action < constants.NUM_FIELDS and status[action] == 0:
                values[action] = - np.inf
                continue
            next_status = tuple([0 if e==action else harvested for e,harvested in enumerate(status)])
            reward = value_matrix[action, t] if action < constants.NUM_FIELDS else 0
            values[action] = reward + tp.matrix[2*wt_1+wt, 2*wt+0] * state_values[(t+1, wt, 0, next_status)] + tp.matrix[2*wt_1+wt, 2*wt+1] * state_values[(t+1, wt, 1, next_status)]

        policy[q] = max(values, key=values.get)
        state_values[q] = values[policy[q]]
        
    expected_init_value = 0
    for w_b2 in [0, 1]:
        for w_b1 in [0, 1]:
            stationary_prob = tp.pi_0 ** (2 - w_b2 - w_b1) * tp.pi_1 ** (w_b2 + w_b1)
            for w_b0 in [0, 1]:
                expected_init_value += stationary_prob * tp.matrix[2*w_b2 + w_b1, 2*w_b1 + w_b0] * state_values[(0, w_b1, w_b0, init_status)]

    return policy, expected_init_value

def stochastic_programming(constants, tp, value_matrix, mode='fixed'):
    schedule_space = []
    make_schedule_space(constants.TIME_LENGTH, constants.NUM_FIELDS, 0, [], schedule_space, mode)
    
    best_schedule = [constants.NUM_FIELDS] * constants.TIME_LENGTH
    best_expected_value = -np.inf
    init_prob_array = np.array([tp.pi_0**2, tp.pi_0*tp.pi_1, tp.pi_1*tp.pi_0, tp.pi_1**2])
    
    for schedule in schedule_space:
        trans_prob_matrix = init_prob_array.copy()
        expected_value = 0
        for t,s_t in enumerate(schedule):
            trans_prob_matrix = trans_prob_matrix @ tp.matrix
            if s_t == constants.NUM_FIELDS: continue
            value_array = np.array([value_matrix[s_t, t],0,value_matrix[s_t, t],0])
            expected_value += trans_prob_matrix @ value_array
        
        if expected_value > best_expected_value:
            best_expected_value = expected_value
            best_schedule = schedule
        
    return best_schedule, best_expected_value

def make_schedule_space(T, N, t, current_schedule, all_schedules, mode):
    if t >= T:
        all_schedules.append(current_schedule)
    else:
        if mode == 'fixed':
            for field in range(N + 1):
                if field in current_schedule and field != N: continue
                make_schedule_space(T, N, t+1, current_schedule + [field], all_schedules, mode)
        elif mode == 'flexible':
            for field in range(N):
                make_schedule_space(T, N, t+1, current_schedule + [field], all_schedules, mode)
                           
def precompute_probabilities(tp, T):
    prob = np.array([
        tp.pi_0**2,
        tp.pi_0*tp.pi_1,
        tp.pi_1*tp.pi_0,
        tp.pi_1**2
    ])
    prob_list = []
    for _ in range(T):
        prob = prob @ tp.matrix
        prob_list.append(prob.copy())
    return prob_list

def precompute_rewards(value_matrix, prob_list):
    N, T_plus1 = value_matrix.shape
    T = T_plus1 - 1
    reward = np.zeros((N, T_plus1))
    for s in range(N):
        for t in range(T):
            v = value_matrix[s, t]
            reward[s, t] = prob_list[t] @ np.array([0, v-value_matrix[s,T], 0, v-value_matrix[s,T]])
    return reward

# TODO: コメントを書く
def stochastic_programming_dp(constants, tp, value_matrix):
    N, T_plus1 = value_matrix.shape
    T = T_plus1-1
    
    prob_list = precompute_probabilities(tp, T)
    reward = precompute_rewards(value_matrix, prob_list)

    dp = [{} for _ in range(T_plus1)]
    parent = [{} for _ in range(T_plus1)]

    dp[0][0] = sum(value_matrix[:, T])

    for t in range(T):
        for mask, val in dp[t].items():
            if mask not in dp[t+1] or dp[t+1][mask] < val:
                dp[t+1][mask] = val
                parent[t+1][mask] = (mask, N)
                
            for s in range(N):
                if (mask >> s) & 1: continue
                next_mask = mask | (1 << s)
                new_val = val + reward[s, t]

                if next_mask not in dp[t+1] or dp[t+1][next_mask] < new_val:
                    dp[t+1][next_mask] = new_val
                    parent[t+1][next_mask] = (mask, s)

    final_mask = max(dp[T], key=lambda m: dp[T][m])
    best_expected_value = dp[T][final_mask]

    schedule = [None] * T
    mask = final_mask
    for t in reversed(range(T)):
        prev_mask, action = parent[t+1][mask]
        schedule[t] = action
        mask = prev_mask

    return schedule, best_expected_value

def make_profile_distribution(constants,tp):
    profile_distribution = {}
    sequences = product([0, 1], repeat=constants.TIME_LENGTH+1)
    for seq in sequences:
        seq = tuple(seq)
        for t in range(-1, constants.TIME_LENGTH):
            if t == 0:
                prob *= np.array([
                    tp.pi_0,
                    tp.pi_1
                ]) @ np.array([
                    [tp.matrix[0 + seq[t-1], seq[t-1] * 2 + seq[t]]],
                    [tp.matrix[1 + seq[t-1], seq[t-1] * 2 + seq[t]]]
                ])
            elif t == -1:
                prob = tp.pi_1 if seq[t] == 1 else tp.pi_0
            else:
                prob *= tp.matrix[seq[t-2] * 2 + seq[t-1], seq[t-1] * 2 + seq[t]]
        profile_distribution[seq] = prob
    return profile_distribution

def make_schedule_distribution_from_p(constants, profile_distribution, policy):
    schedules = [[0 for _ in range(constants.TIME_LENGTH)] for _ in range(len(profile_distribution))]
    for index, (w, _) in enumerate(profile_distribution.items()):
        status = tuple([1 for _ in range(constants.NUM_FIELDS)])
        for t in range(constants.TIME_LENGTH):
            action = policy[(t, w[t-1], w[t], status)]
            schedules[index][t] = action
            if action != constants.NUM_FIELDS:
                status = tuple([0 if n==action else harvested for n,harvested in enumerate(status)])
        schedules[index] = tuple(schedules[index])
    return [ (w, prob, sched) for (w, prob), sched in zip(profile_distribution.items(), schedules) ]

def make_schedule_distribution_from_s(constants, profile_distribution, schedule):
    schedules = [schedule for _ in range(len(profile_distribution))]
    for index, (w, _) in enumerate(profile_distribution.items()):
        schedules[index] = [schedule[t] if w[t]==1 else constants.NUM_FIELDS for t in range(constants.TIME_LENGTH)]
    return [ (w, prob, sched) for (w, prob), sched in zip(profile_distribution.items(), schedules) ]

def calc_stability(constants, zips):
    probs = np.zeros((constants.NUM_FIELDS, constants.TIME_LENGTH), dtype=float)
    for n in range(constants.NUM_FIELDS):
        for t in range(constants.TIME_LENGTH):
            for _, prob, sched in zips:
                if sched[t] == n:
                    probs[n, t] += float(prob[0])

    entropies = np.zeros((constants.NUM_FIELDS, constants.TIME_LENGTH), dtype=float)
    for n in range(constants.NUM_FIELDS):
        for t in range(constants.TIME_LENGTH):
            p = probs[n, t]
            if p == 0 or p == 1:
                entropy = 0.0
            else:
                entropy = - (p * np.log2(p) + (1 - p) * np.log2(1 - p))
            entropies[n, t] = float(entropy)
    stability = float(np.mean(entropies))
    return stability

def calc_robustness(constants, zips):
    ex_unharvested = 0.0
    for _, prob, sched in zips:
        mask = 0
        for t in range(constants.TIME_LENGTH):
            if sched[t] != constants.NUM_FIELDS:
                mask |= (1 << sched[t])
        harvested = mask.bit_count()  
        unharvested = constants.NUM_FIELDS - harvested
        ex_unharvested += float(prob[0]) * unharvested
    return ex_unharvested