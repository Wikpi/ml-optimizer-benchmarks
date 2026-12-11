import numpy as np

from framework.activation import rectified_linear_unit
from framework.activation import softmax

from util.core import check_valid_count


class NeuralNetwork:
    rng: np.random.Generator

    layers: list[NetworkLayer]
    layer_inputs: list[np.ndarray]
    layer_outputs: list[np.ndarray]


    def __init__(self, rng: np.random.Generator, n_inputs: int, n_layers: int, n_neurons: int) -> None:
        if not check_valid_count(n_inputs):
            raise ValueError("NeuralNetwork: input count must be a positive integer.")
        if not check_valid_count(n_layers):
            raise ValueError("NeuralNetwork: layer count must be a positive integer.")
        if not check_valid_count(n_neurons):
            raise ValueError("NeuralNetwork: layer neuron count must be a positive integer.")
        
        self.rng = rng
        self.layers = []
        
        for idx in range(n_layers):
            new_layer: NetworkLayer

            if idx > 0:
                previous_layer: NetworkLayer = self.layers[idx - 1]

                new_layer = NetworkLayer(rng, previous_layer.n_neurons, n_neurons)
            else:
                new_layer = NetworkLayer(rng, n_inputs, n_neurons)
                
            self.layers.append(new_layer)
    

    def forward(self, new_input: np.ndarray) -> np.ndarray:
        self.layer_inputs = []
        self.layer_outputs = []
        
        output: np.ndarray = new_input
        
        for idx, layer in enumerate(self.layers):
            self.layer_inputs.append(output)
            
            output: np.ndarray = layer.forward(output) 
            if idx < len(self.layers) - 1:
                output = rectified_linear_unit(output)

            self.layer_outputs.append(output)
        
        return softmax(output)


    def backward(self, predictions: np.ndarray, labels: np.ndarray) -> None:
        n_batch: int = len(labels)
        
        gradient = predictions.copy()
        gradient[np.arange(n_batch), labels] -= 1
        gradient /= n_batch

        for idx, layer in reversed(list(enumerate(self.layers))):
            if idx < len(self.layers) - 1:    
                gradient *= rectified_linear_unit(self.layer_outputs[idx], backward=True)

            gradient = layer.backward(self.layer_inputs[idx], gradient)


class NetworkLayer:
    rng: np.random.Generator

    weights: np.ndarray
    d_weights: np.ndarray
    
    biases: np.ndarray
    d_biases: np.ndarray
    
    n_neurons: int


    def __init__(self, rng: np.random.Generator, n_inputs: int, n_neurons: int) -> None:
        if not check_valid_count(n_inputs):
            raise ValueError("NetworkLayer: input count must be a positive integer.")
        if not check_valid_count(n_neurons):
            raise ValueError("NetworkLayer: neuron count must be a positive integer.")
        
        self.rng = rng

        self.weights = 0.01 * rng.standard_normal((n_inputs, n_neurons))
        self.d_weights = np.zeros_like(self.weights)

        self.biases = np.zeros((1, n_neurons))
        self.d_biases = np.zeros_like(self.biases)
        
        self.n_neurons = n_neurons


    def forward(self, new_input: np.ndarray) -> np.ndarray:
        return np.dot(new_input, self.weights) + self.biases


    def backward(self, new_input: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        self.d_weights = np.dot(new_input.T, gradient)
        self.d_biases = np.sum(gradient, axis=0, keepdims=True)

        return np.dot(gradient, self.weights.T)


def check_valid_network(network: NeuralNetwork) -> bool:
    return isinstance(network, NeuralNetwork)


def check_valid_network_layer(layer: NetworkLayer) -> bool:
    return isinstance(layer, NetworkLayer)