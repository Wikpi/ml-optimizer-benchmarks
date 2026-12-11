import numpy as np

from framework.model import NeuralNetwork, NetworkLayer, check_valid_network, check_valid_network_layer


class Optimizer:
    name: str
    learning_rate: float


    def __init__(self) -> None:
        pass
    

    def update(self, model: NeuralNetwork) -> None:
        pass


class Adam(Optimizer):
    epsilon: float

    first_moment_decay_rate: float
    second_moment_decay_rate: float

    weight_first_moment: list[np.ndarray] | None
    bias_first_moment: list[np.ndarray] | None

    weight_second_moment: list[np.ndarray] | None
    bias_second_moment: list[np.ndarray] | None

    iteration: int


    def __init__(self, new_learning_rate: float, new_epsilon: float, new_first_moment_decay_rate: float, new_second_moment_decay_rate: float) -> None:
        if new_learning_rate <= 0:
            raise ValueError("Adam: invalid learning rate provided.")
        if new_epsilon <= 0:
            raise ValueError("Adam: invalid epsilon provided.")
        if new_first_moment_decay_rate < 0 or new_first_moment_decay_rate >= 1:
            raise ValueError("Adam: invalid first moment decay rate provided.")
        if new_second_moment_decay_rate < 0 or new_second_moment_decay_rate >= 1:
            raise ValueError("Adam: invalid second moment decay rate provided.")
        
        self.name = "Adam"

        self.learning_rate = new_learning_rate
        self.epsilon = new_epsilon
        self.first_moment_decay_rate = new_first_moment_decay_rate
        self.second_moment_decay_rate = new_second_moment_decay_rate

        self.weight_first_moment = None
        self.bias_first_moment = None
        self.weight_second_moment = None
        self.bias_second_moment = None

        self.iteration = 0
    

    def update(self, model: NeuralNetwork) -> None:
        if not check_valid_network(model):
            raise ValueError("Adam: invalid model provided.")

        network_layers: list[NetworkLayer] = model.layers

        if (
            self.weight_first_moment is None 
            or self.bias_first_moment is None
            or self.weight_second_moment is None 
            or self.bias_second_moment is None
        ):
            self.init_parameters(network_layers)
        
        self.iteration += 1

        for idx, layer in enumerate(network_layers):
            if not check_valid_network_layer(layer):
                raise ValueError("Adam: invalid network layer provided.")

            self.weight_first_moment[idx] = self.first_moment_decay_rate * self.weight_first_moment[idx] + (1 - self.first_moment_decay_rate) * layer.d_weights
            self.weight_second_moment[idx] = self.second_moment_decay_rate * self.weight_second_moment[idx] + (1 - self.second_moment_decay_rate) * np.square(layer.d_weights)

            self.bias_first_moment[idx] = self.first_moment_decay_rate * self.bias_first_moment[idx] + (1 - self.first_moment_decay_rate) * layer.d_biases
            self.bias_second_moment[idx] = self.second_moment_decay_rate * self.bias_second_moment[idx] + (1 - self.second_moment_decay_rate) * np.square(layer.d_biases)

            corrected_weight_first_moment: np.ndarray = self.weight_first_moment[idx] / (1 - self.first_moment_decay_rate**self.iteration)
            corrected_weight_second_moment: np.ndarray = self.weight_second_moment[idx] / (1 - self.second_moment_decay_rate**self.iteration)

            corrected_bias_first_moment: np.ndarray = self.bias_first_moment[idx] / (1 - self.first_moment_decay_rate**self.iteration)
            corrected_bias_second_moment: np.ndarray = self.bias_second_moment[idx] / (1 - self.second_moment_decay_rate**self.iteration)

            layer.weights -= self.learning_rate * corrected_weight_first_moment / (self.epsilon + np.sqrt(corrected_weight_second_moment))
            layer.biases -= self.learning_rate * corrected_bias_first_moment / (self.epsilon + np.sqrt(corrected_bias_second_moment))
    

    def init_parameters(self, network_layers: list[NetworkLayer]) -> None:
        self.weight_first_moment = []
        self.bias_first_moment = []
        self.weight_second_moment = []
        self.bias_second_moment = []
        
        for layer in network_layers:
            if not check_valid_network_layer(layer):
                raise ValueError("Adam: invalid network layer provided.")
            
            self.weight_first_moment.append(np.zeros_like(layer.weights))
            self.bias_first_moment.append(np.zeros_like(layer.biases))
            self.weight_second_moment.append(np.zeros_like(layer.weights))
            self.bias_second_moment.append(np.zeros_like(layer.biases))


class RMSProp(Optimizer):
    decay: float
    epsilon: float

    weight_squared_average: list[np.ndarray] | None
    bias_squared_average: list[np.ndarray] | None


    def __init__(self, new_learning_rate: float, new_decay: float, new_epsilon: float) -> None:
        if new_learning_rate <= 0:
            raise ValueError("RMSProp: invalid learning rate provided.")
        if new_epsilon <= 0:
            raise ValueError("RMSProp: invalid epsilon provided.")
        if new_decay < 0 or new_decay >= 1:
            raise ValueError("RMSProp: invalid decay rate provided.")
        
        self.name = "RMSProp"

        self.learning_rate = new_learning_rate
        self.decay = new_decay
        self.epsilon = new_epsilon

        self.weight_squared_average = None
        self.bias_squared_average = None
    

    def update(self, model: NeuralNetwork) -> None:
        if not check_valid_network(model):
            raise ValueError("RMSProp: invalid model provided.")

        network_layers: list[NetworkLayer] = model.layers

        if self.weight_squared_average is None or self.bias_squared_average is None:
            self.init_parameters(network_layers)

        for idx, layer in enumerate(network_layers):
            if not check_valid_network_layer(layer):
                raise ValueError("RMSProp: invalid network layer provided.")

            self.weight_squared_average[idx] = self.decay * self.weight_squared_average[idx] + (1 - self.decay) * np.square(layer.d_weights)
            self.bias_squared_average[idx] = self.decay * self.bias_squared_average[idx] + (1 - self.decay) * np.square(layer.d_biases)

            layer.biases -= self.learning_rate * layer.d_biases / (self.epsilon + np.sqrt(self.bias_squared_average[idx]))
            layer.weights -= self.learning_rate * layer.d_weights / (self.epsilon + np.sqrt(self.weight_squared_average[idx]))


    def init_parameters(self, network_layers: list[NetworkLayer]) -> None:
        self.weight_squared_average = []
        self.bias_squared_average = []
        
        for layer in network_layers:
            if not check_valid_network_layer(layer):
                raise ValueError("RMSProp: invalid network layer provided.")

            self.weight_squared_average.append(np.zeros_like(layer.weights))
            self.bias_squared_average.append(np.zeros_like(layer.biases))


class SGDWithMomentum(Optimizer):
    momentum: float
    
    bias_velocity: list[np.ndarray] | None
    weight_velocity: list[np.ndarray] | None


    def __init__(self, new_learning_rate: float, new_momentum: float) -> None:
        if new_learning_rate <= 0:
            raise ValueError("SGDWithMomentum: invalid learning rate provided.")
        if new_momentum < 0 or new_momentum >= 1:
            raise ValueError("SGDWithMomentum: invalid momentum provided.")
        
        self.name = "SGD"

        self.learning_rate = new_learning_rate
        self.momentum = new_momentum

        self.weight_velocity = None
        self.bias_velocity = None


    def update(self, model: NeuralNetwork) -> None:
        if not check_valid_network(model):
            raise ValueError("SGDwithMomentum: invalid model provided.")

        network_layers: list[NetworkLayer] = model.layers
        
        if self.bias_velocity is None or self.weight_velocity is None:
            self.init_parameters(network_layers)

        for idx, layer in enumerate(network_layers):
            if not check_valid_network_layer(layer):
                raise ValueError("SGDwithMomentum: invalid network layer provided.")

            self.weight_velocity[idx] = self.momentum * self.weight_velocity[idx] - self.learning_rate * layer.d_weights
            self.bias_velocity[idx] = self.momentum * self.bias_velocity[idx] - self.learning_rate * layer.d_biases

            layer.weights += self.weight_velocity[idx]
            layer.biases += self.bias_velocity[idx]
    

    def init_parameters(self, network_layers: list[NetworkLayer]) -> None:
        self.weight_velocity = []
        self.bias_velocity = []
        
        for layer in network_layers:
            if not check_valid_network_layer(layer):
                raise ValueError("SGDwithMomentum: invalid network layer provided.")

            self.weight_velocity.append(np.zeros_like(layer.weights))
            self.bias_velocity.append(np.zeros_like(layer.biases))