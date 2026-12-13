"""Educational content: equations, symbol tables, code locations and viva questions."""

EQUATIONS = [
    dict(name="Reservoir state update", latex=r"x(t)=(1-a)\,x(t-1)+a\,\tanh\!\big(W_{in}u(t)+W\,x(t-1)+b\big)",
         meaning="The reservoir is a large recurrent layer. At every hour it mixes the new input with its own previous state, so its state becomes a compressed memory of the recent past.",
         why="Gives the network memory and a rich non-linear re-representation of the inputs without training any recurrent weight.",
         effect="Large ρ or small leaking rate = longer memory. Large input scaling = stronger non-linearity (saturation of tanh).",
         code="esn_model.py → EchoStateNetwork.step() and .run()",
         symbols=[("u(t)", "input vector at hour t (weather, calendar, lagged rentals)", "d × 1"),
                  ("x(t)", "reservoir state, one value per neuron", "N × 1"),
                  ("W_in", "random fixed input weights", "N × d"),
                  ("W", "random fixed recurrent weights, rescaled to spectral radius ρ", "N × N"),
                  ("b", "random fixed bias", "N × 1"),
                  ("a", "leaking rate in (0,1]; a = 1 gives the standard ESN", "scalar"),
                  ("tanh", "squashing activation, output in (−1, 1)", "element-wise")]),
    dict(name="Output (readout)", latex=r"\hat y(t)=W_{out}\,[\,1;\,u(t);\,x(t)\,]",
         meaning="The prediction is a linear combination of a constant, the raw input and every reservoir neuron.",
         why="All non-linearity lives in the fixed reservoir, so learning reduces to a linear problem with a closed-form solution.",
         effect="Only these weights are learned. Including u(t) lets the readout use inputs directly as well as through the reservoir.",
         code="esn_model.py → EchoStateNetwork.design_matrix() and .readout()",
         symbols=[("ŷ(t)", "predicted next-hour rentals (standardised)", "1 × 1"),
                  ("W_out", "trainable readout weights", "1 × (1+d+N)"),
                  ("[1; u; x]", "bias term, input and state stacked", "(1+d+N) × 1")]),
    dict(name="Ridge-regression readout", latex=r"W_{out}=Y X^{\top}\big(X X^{\top}+\lambda I\big)^{-1}",
         meaning="Finds the readout weights that minimise squared error plus a penalty λ‖W_out‖², using all training hours at once.",
         why="One linear solve replaces gradient descent. The penalty stops the 300+ correlated reservoir features from over-fitting.",
         effect="Small λ = fits training data tightly (risk of over-fitting); large λ = smoother, more biased readout. Tuned on validation data.",
         code="esn_model.py → EchoStateNetwork.fit_readout() (solved with scipy.linalg.solve, never an explicit inverse)",
         symbols=[("X", "matrix whose columns are [1; u(t); x(t)] for training hours", "(1+d+N) × T"),
                  ("Y", "row of training targets", "1 × T"),
                  ("λ", "ridge regularisation strength", "scalar"),
                  ("I", "identity matrix", "(1+d+N) × (1+d+N)")]),
    dict(name="Spectral-radius scaling", latex=r"W \leftarrow \frac{\rho_{target}}{\rho(W_{rand})}\,W_{rand},\qquad \rho(W)=\max_i|\lambda_i(W)|",
         meaning="Random W is divided by its largest absolute eigenvalue and multiplied by the chosen ρ.",
         why="ρ controls how long past information echoes in the reservoir and whether the dynamics stay stable.",
         effect="ρ < 1 is the usual guideline for the Echo State Property; ρ near 1 gives long memory; ρ ≫ 1 usually gives unstable, chaotic states.",
         code="esn_model.py → EchoStateNetwork.__init__() and spectral_radius()",
         symbols=[("λ_i(W)", "eigenvalues of W", "complex"), ("ρ", "spectral radius", "scalar")]),
]

ESP_TEXT = """**Echo State Property (ESP).** After enough steps the reservoir state should depend on the *input history* and not on the arbitrary initial state x(0): the effect of the start-up state must fade ("echo out"). Then the same input always produces the same state, which is what makes a fixed reservoir usable.

**Why spectral radius matters.** If all eigenvalues of W lie inside the unit circle, the linear part of the update contracts perturbations, so two different starting states converge. Because tanh has slope ≤ 1, ρ(W) < 1 is a commonly used *rule of thumb* for the ESP (strictly, the sufficient condition is σ_max(W) < 1; with non-zero inputs ρ slightly above 1 can still work). The Mathematical Lab lets you test this by running two reservoirs from different initial states.

**Washout period.** The first few states still contain traces of x(0). They are discarded before fitting the readout."""

HYPERPARAMETERS = [
    ("Reservoir size N", "Number of neurons. More neurons give a richer feature space but a bigger solve (cost ~ (1+d+N)³) and more risk of over-fitting."),
    ("Spectral radius ρ", "Memory/stability dial (see ESP). Typical 0.8–1.0."),
    ("Input scaling", "Scale of W_in. Small = nearly linear reservoir, large = saturated tanh."),
    ("Sparsity", "Fraction of zeros in W. High sparsity (0.9) makes cheaper, more diverse dynamics."),
    ("Leaking rate a", "Speed of state update. Small a = slow, smooth reservoir with long memory."),
    ("Ridge λ", "Regularisation strength of the readout."),
    ("Washout", "Number of initial steps ignored when fitting the readout."),
    ("Sequence length L", "How many past hourly rental counts are fed in as input features."),
    ("Random seed", "Makes W_in, W and b reproducible."),
]

VIVA = [
    ("Why is an ESN not trained with back-propagation?", "Because W_in and W are fixed random matrices. Only W_out is learned, and it enters the model linearly, so ridge regression gives it in closed form."),
    ("What are the epochs of an ESN?", "There are none. The reservoir is run once over the data to collect states, then one linear system is solved."),
    ("Why did you remove casual and registered?", "cnt = casual + registered. Using them would hand the answer to the model (target leakage)."),
    ("Why encode hour with sine and cosine?", "Hour 23 and hour 0 are neighbours. Sine/cosine place the hours on a circle so that closeness is preserved."),
    ("Why chronological splitting?", "Shuffling would let the model train on hours after the ones it is tested on. Time series must be split in order."),
    ("Why fit the scaler on training data only?", "Fitting on all data would leak the mean/min/max of the future into training."),
    ("What does the washout do?", "Removes the first states, which still depend on the arbitrary zero initial state."),
    ("What happens if ρ > 1?", "The echo state property is often lost: states may depend on x(0), become unstable or saturate."),
    ("Why ridge regression and not plain least squares?", "X Xᵀ is nearly singular because reservoir neurons are correlated; λI stabilises the solution and reduces over-fitting."),
    ("Is ridge regression a second model?", "No. It is only the algorithm that trains the ESN readout; the predictor is the ESN."),
    ("Why are test metrics not shown straight after training?", "Hyper-parameters are chosen on validation data. The test set is evaluated once, at the end, so it stays an honest estimate."),
]
