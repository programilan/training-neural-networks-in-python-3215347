import numpy as np

class Perceptron:
    """A single neuron with the sigmoid activation function.
       Attributes:
          inputs: The number of inputs in the perceptron, not counting the bias.
          bias:   The bias term. By default it's 1.0."""
    
    inputs:  int = 0
    bias:    float = 1.0
    weights: list[float] = []

    def __init__(self, inputs: int, bias: float = 1.0):
        """Return a new Perceptron object with the specified number of inputs (+1 for the bias).""" 
        self.inputs = inputs
        self.bias = bias
        self.weights = np.random.rand(inputs + 1)

    def run(self, x: list[float]):
        """Run the perceptron. x is a python list with the input values."""
        # x has weights for both inputs and the bias
        x_sum = np.dot(np.append(x, self.bias), self.weights)
        return self.sigmoid(x_sum)
    
    def set_weights(self, w_init: list[float]):
        self.weights = list(w_init) # make a copy so later changes to w_init do not affect self

    def sigmoid(self, x: float):
        return 1.0 / (1.0 + np.exp(-x)) # 1 / (1 + e^(-x))


# code tests

neuron: Perceptron = Perceptron(inputs=2)
# [linearly separable logic gates:]
# neuron.set_weights([10, 10, -15]) #AND
# neuron.set_weights([10, 10, -5]) #OR
# neuron.set_weights([-10, -10, 15]) #NAND
neuron.set_weights([-10, -10, 5]) #NOR

print("Gate:")
print("0 0 = {0:.10f}".format(neuron.run([0,0])))
print("0 1 = {0:.10f}".format(neuron.run([0,1])))
print("1 0 = {0:.10f}".format(neuron.run([1,0])))
print("1 1 = {0:.10f}".format(neuron.run([1,1])))

