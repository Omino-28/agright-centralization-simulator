import math
# ======================================================================================== #
class Constants:
    def __init__(self):
        # Define MODES available in the solver
        self.MODES = [ 'Policy', 'Schedule', 'FlexibleSchedule' ]
        
        # 👻 Define constants for computational complexity
        self.TIME_LENGTH = 15
        self.NUM_FIELDS = 10
# ======================================================================================== #