import math, numpy as np
# Limited to two-state second-order Markov =============================================== #
class TransitionProbabilities:
    def __init__(self):
        # Initialize as a matrix of zeros
        # Shape: (2^2, 2^2) for second-order Markov with 2 states
        self.matrix = np.zeros((2 ** 2, 2 ** 2))
        
        # 👻 Parameters for reducing degrees of freedom (If you change these, you need to overwrite this section)
        """
            Limited matrix structure:
            States: 00, 01, 10, 11
            Stay ratio: k, Bias ratio: l
            Transition probabilities:
            ===========================================================
            || From▼To▶︎ ||    00    |    01    |    10    |    11    ||
            ===========================================================
            ||    00    ||     p    |  1 - p   |     0    |     0    ||
            -----------------------------------------------------------
            ||    01    ||     0    |     0    |  1 - k*q |    k*q   ||
            -----------------------------------------------------------
            ||    10    ||    k*p   |  1 - k*p |     0    |     0    ||
            -----------------------------------------------------------
            ||    11    ||     0    |     0    |   1 - q  |     q    ||
            ===========================================================
        """
        # --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- *
        # 1. 👻 Ratio of two sequential state transition prob. (ex: 1,0 -> 0) to three sequential state transition prob. (ex: 0,0 -> 0)
        #    Weather characteristics : STAY_RATIO < 1 
        self.stay_ratio = 0.75
        # --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- *
        # 2. 👻 Ratio of the probability of three consecutive 0s (q) to the probability of three consecutive 1s (p)
        #    Domain : 0 < BIAS_RATIO < 1 / q
        self.bias_ratio = 0.75
        # --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- *
        # 3. Bounds of stationary distribution probability of state 1
        #    ⚠️ Calculated from STAY_RATIO and BIAS_RATIO
        self.pi_1_bounds = self.get_pi1_bounds(self.stay_ratio, self.bias_ratio)
        print(' ')
        print("===== ### Check!!! ### ===============================================================")
        print(' ')
        print(" # Please set PI_1 within the following bounds if you want to do that. :", [round(bound, 2) for bound in self.pi_1_bounds])
        print(" # e.x. >> tp.set_sunny_rate(0.7)")
        print(' ')
        print("======================================================================================")
        print(' ')
        # --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- * --- *
        # 4. Stationary distribution probability of state 1 ( ⚠️ to be set later )
        self.pi_1 = (self.pi_1_bounds[0] + self.pi_1_bounds[1]) / 2
        self.pi_0 = 1 - self.pi_1
        # Initialize the transition matrix as a numpy array
        self.matrix = np.array(self.get_markov_matrix(self.stay_ratio, self.bias_ratio, self.pi_0))
    # ==================================================================================== #
    def get_pi1_bounds(self, stay_ratio, bias_ratio):
        k = stay_ratio
        l = bias_ratio

        # Set bounds for q
        # S.T.: 0.5 <= q <= 1.0 and 0.5 <= l*q <= 1.0
        # " 0.5 <= q,l*q " means sticky of state 1 and state 0
        q_min = max(0.5, 0.5 / l)
        q_max = min(1.0, 1.0 / l)

        # Check feasibility
        if q_min >= q_max:
            return "指定された l では q の制約 (0.5 <= q, p <= 1) を満たせません。"

        # Calculate bounds for pi_1 based on q bounds
        bounds = []
        for q in [q_min, q_max]:
            p = l * q
            
            # Check edge cases
            if abs(q - 1.0) < 1e-12:
                bounds.append(1.0 if l <= 1.0 else 0.0)
            if abs(p - 1.0) < 1e-12:
                bounds.append(0.0)

            # Calculate stationary distribution pi_1
            term1 = k * p * (1 - q)
            term2 = 2 * (1 - p) * (1 - q)
            term3 = k * q * (1 - p)
            num = (1 - q + k * q) * (1 - p)
            den = term1 + term2 + term3
            bounds.append(num / den)
        bounds = (min(bounds), max(bounds))
        return bounds
    # ==================================================================================== #
    def set_sunny_rate(self, pi_1):
        if not (self.pi_1_bounds[0] <= pi_1 <= self.pi_1_bounds[1]):
            return f"pi_1 must be between {self.pi_1_bounds[0]} and {self.pi_1_bounds[1]}"
        self.pi_1 = pi_1
        self.pi_0 = 1 - pi_1
        # Update the transition matrix
        self.matrix = np.array(self.get_markov_matrix(self.stay_ratio, self.bias_ratio, self.pi_0))
    # ==================================================================================== #
    def get_markov_matrix(self, stay_ratio, bias_ratio, pi_0):
        k = stay_ratio
        l = bias_ratio
        
        # Input validation
        if not (0 < k < 1):
            return f"stay_ratio must be between 0 and 1"
        if not (0 < l):
            return f"bias_ratio must be greater than 0"
        if not (0 < pi_0 < 1):
            return f"pi_0 must be between 0 and 1"
        
        # Coefficients for quadratic equation in q
        a = ( 2 * pi_0 - 1 ) * ( 1- k ) * l
        b = ( pi_0 * k * l
            + pi_0 * k
            - 2 * pi_0 * l
            - k * l
            - 2 * pi_0
            + l
            + 1 )
        c = 2 * pi_0 - 1
        
        # Solve quadratic equation for q
        q_candidates = []
        if abs(a) < 1e-12:
            if abs(b) > 1e-12:
                q_candidates.append(-c / b)
        else:
            discriminant = b**2 - 4*a*c
            if discriminant >= 0:
                sqrt_d = math.sqrt(discriminant)
                q_candidates.append((-b + sqrt_d) / (2 * a))
                q_candidates.append((-b - sqrt_d) / (2 * a))

        # Select valid q candidates
        selected_qs = []
        for q in q_candidates:
            p = l * q
            pi_01 = pi_0 * ( 1 -p ) / ( 1 + k * p - p ) # = pi_10
            pi_00 = k * p * pi_01 / ( 1 - p )
            pi_11 = k * q * pi_01 / ( 1 - q )
            
            # Validate conditions    
            if not 1/2 <= q <= 1:
                continue
            if not 1/2 <= p <= 1:
                continue
            if not all( 0 <= stationary_prob <= 1 for stationary_prob in [pi_01, pi_00, pi_11] ):
                continue
            selected_qs.append(q)
        if not selected_qs:
            return "No valid q found. Please check input values."
        if len(selected_qs) > 1:
            print("Candidates:", selected_qs)
            return "Multiple valid q found. Please refine input values."
        
        # Finalize transition matrix
        q = selected_qs[0]
        p = l * q
        matrix = [
            [p, 1-p, 0, 0],
            [0, 0, 1-k*q, k*q],
            [k*p, 1-k*p, 0, 0],
            [0, 0, 1-q, q]
        ]
        return matrix
# ======================================================================================== #
class StateSpace(list):
    def __init__(self, constants):
        super().__init__()
        self.num_fields = constants.NUM_FIELDS
        self.time_length = constants.TIME_LENGTH
        self.status_list = []
        self.make_status_list(0, [])
        self.make_states(0, [])
    # ==================================================================================== #
    def make_status_list(self, n, status):
        if n >= self.num_fields:
            self.status_list.append(tuple(status))
        else:
            for harvested in [1, 0]:
                self.make_status_list(n+1, status.copy() + [harvested])
    # ==================================================================================== #
    def make_states(self, m, state):
        if m == 0:
            for t in range(self.time_length, -1, -1):
                self.make_states(m+1, [t])
        elif m == 1 or m == 2:
            for w in [0, 1]:
                self.make_states(m+1, state.copy() + [w])
        elif m == 3:
            for status in self.status_list:
                self.make_states(m+1, state.copy() + [status])
        elif m == 4:
            self.append(tuple(state))
# ======================================================================================== #