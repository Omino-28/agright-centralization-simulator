import params.constants as constants
import params.values as values
import params.markov as markov
import engine as engine
import random
import math
import numpy as np
import time
import csv
# ======================================================================================== #
if __name__ == "__main__":
    consts = constants.Constants()
    tp = markov.TransitionProbabilities()
    state_space = markov.StateSpace(consts)
    
    # 👻 Peak times for each field
    # peaks = [ int(round(random.uniform(0, consts.TIME_LENGTH), 0)) for _ in range(consts.NUM_FIELDS) ]
    peaks = tuple([ i*(consts.TIME_LENGTH//(consts.NUM_FIELDS//2)) + 1 for i in range(consts.NUM_FIELDS//2) for _ in range(2) ])
    val_matrix = values.Values(consts, peaks).matrix
    
    print("* ------ * ------ * ------ * ------ * ------ * ------ * ------ * ------ * ------ *\n")
    print(f"{'Total States':<12}:  {len(state_space)}")
    print(f"{'TimeLength':<12}:  {consts.TIME_LENGTH}")
    print(f"{'NumFields':<12}:  {consts.NUM_FIELDS}")
    print(f"{'Peaks':<12}:  {peaks}")
    print("Value Matrix:")
    for field in range(consts.NUM_FIELDS):
        print(f" Field {field:<2}: ", [ round(val, 2) for val in val_matrix[field].tolist() ])

    # 👻 Solver mode
    # mode = consts.MODES[0]
    for mode in consts.MODES[:2]:
        # Prepare csv files
        ex_file = "./outputs/" + "expected_" + mode + ".csv"
        re_file = "./outputs/" + "realized_" + mode + ".csv"
        with open(ex_file, 'a') as f:
            writer = csv.writer(f)
            writer.writerow(["PI_1"] + 
                            ["TP_00to0", "TP_01to0", "TP_10to0", "TP_11to0"] +
                            ["Peak_" + str(n) for n in range(consts.NUM_FIELDS)] + 
                            ["Optimality"])
        with open(re_file, 'a') as f:
            writer = csv.writer(f)
            writer.writerow(["PI_1"] + 
                            ["TP_00to0", "TP_01to0", "TP_10to0", "TP_11to0"] +
                            ["Peak_" + str(n) for n in range(consts.NUM_FIELDS)] +  
                            ["Stability"] +
                            ["Robustness"])
            
        # Calculate bounds with rounding: ceil for lower bound, floor for upper bound
        pi_1_lower = math.ceil(tp.pi_1_bounds[0] * 10) / 10
        pi_1_upper = math.floor(tp.pi_1_bounds[1] * 10) / 10
        for pi_1 in np.arange(pi_1_lower, min(pi_1_upper + 0.01, 1.0), 0.05):
            # Set up
            pi_1 = round(pi_1, 3)
            tp.set_sunny_rate(pi_1)
            
            # For display settings
            start_time = time.time()
            print("\n* Parameters ---- * ------ * ------ * ------ * ------ * ------ * ------ * ------ *")
            print(f"{'Mode':<12}:  {mode}")
            print(f"{'Sunny Rate':<12}:  {pi_1}")
            print("Transition Probability Matrix:")
            for i,state in enumerate(['(Rain, Rain)', '(Rain, No-Rain)', '(No-Rain, Rain)', '(No-Rain, No-Rain)']):
                print(f" {state:<18}: ", [ round(prob, 4) for prob in tp.matrix[i].tolist() ])
            print("* ------ * ------ * ------ * ------ * ------ * ------ * ------ * ------ * ------ *")
            
            # MAIN PART # === % ===== % ===== % ===== % ===== % ===== % ===== % ===== % ===== % ===== % ===== % 
            
            w_profile_distribution = engine.make_profile_distribution(consts,tp)
            if mode == consts.MODES[0]:
                policy, expected_value = engine.dynamic_programming(consts, tp, state_space, val_matrix)
                zips = engine.make_schedule_distribution_from_p(consts, w_profile_distribution, policy)
            elif mode == consts.MODES[1]:
                schedule, expected_value = engine.stochastic_programming_dp(consts, tp, val_matrix)
                zips = engine.make_schedule_distribution_from_s(consts, w_profile_distribution, schedule)
            # elif mode == consts.MODES[2]:
            #     policy, expected_value = engine.stochastic_programming(consts, tp, state_space, val_matrix, mode='flexible')
            stability = engine.calc_stability(consts, zips)
            robustness =engine.calc_robustness(consts, zips)
            print(" ")
            print(f"{'Calc Time':<20}:  {time.time()-start_time}")
            
            # ===== % ===== % ===== % ===== % ===== % ===== % ===== % ===== % ===== % ===== % ===== % ===== % ===== %
            
            with open(ex_file, 'a') as f:
                writer = csv.writer(f)
                writer.writerow([pi_1] + 
                                [tp.matrix[0,0], tp.matrix[1,2], tp.matrix[2,0], tp.matrix[3,2]] +
                                [peak for peak in peaks] + 
                                [expected_value])
                
            with open(re_file, 'a') as f:
                writer = csv.writer(f)
                writer.writerow([pi_1] + 
                                [tp.matrix[0,0], tp.matrix[1,2], tp.matrix[2,0], tp.matrix[3,2]] +
                                [peak for peak in peaks] + 
                                [stability] +
                                [robustness])
                                
# ======================================================================================== #