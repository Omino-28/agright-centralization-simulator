import numpy as np
# ======================================================================================== #
class Values:
    def __init__(self, constants, peaks=None):
        # Initialize as a matrix of zeros
        # Shape: (NUM_FIELDS, TIME_LENGTH + 1) (+1 for handling no action case)
        self.matrix = np.zeros((constants.NUM_FIELDS, constants.TIME_LENGTH + 1))
        
        if peaks is None:
            return
        for field in range(constants.NUM_FIELDS):
            for time in range(constants.TIME_LENGTH + 1):
                self.matrix[field, time] = self.calc_value(constants.TIME_LENGTH, field, time, peaks)
    # 👻 Specify value function ========================================================== #
    def calc_value(self, time_length, field, time, peaks):
        # 👻 Define CONSTANTS for value calculation
        too_early = -5
        too_late = 6
        max_value = 1200
        cleaning_cost = 100
        
        # If time exceeds the TIME_LENGTH, return cleaning cost
        if time >= time_length:
            return - cleaning_cost

        # Calculate value based on peak time
        peak = peaks[field]
        diff = time - peak
        diff = int(diff)
        if not ( too_early <= diff <= too_late ):
            return 0
        if diff < 0:
            return max_value + diff * (max_value / -too_early)
        else:
            return max_value - diff * (max_value / too_late)
# ======================================================================================== #